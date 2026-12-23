#!/usr/bin/env python3
"""Build a standalone permission-isolated macOS `BGExecutor.app` bundle.

macOS TCC (Accessibility & Screen Recording) attributes permissions to the
launching app bundle's Mach-O executable and `CFBundleIdentifier`. Packaging
`scripts/bg_vm_executor.py` inside `BGExecutor.app` isolates Accessibility and
Screen Recording grants to `tech.cormick.bg-executor` instead of Orca or shells.

Usage:
    python3 scripts/build_bg_executor_app.py \\
        --out /Volumes/workspace/bg-rl-live/BGExecutor.app
"""

from __future__ import annotations

import argparse
import json
import plistlib
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_BUNDLE_ID = "tech.cormick.bg-executor"
DEFAULT_APP_NAME = "BGExecutor"
DEFAULT_VENV_PYTHON = Path("/Volumes/workspace/github/nano-areal/.venv/bin/python")
DEFAULT_OUT_PATH = Path("/Volumes/workspace/bg-rl-live/BGExecutor.app")
DEFAULT_LOG_PATH = "/tmp/bg-executor.log"


def _c_escape(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def _render_objc_cocoa_host(
    *,
    python_path: str,
    script_path: str,
    repo_root: str,
    default_host: str,
    default_port: int,
    log_path: str = DEFAULT_LOG_PATH,
) -> str:
    """Render native Objective-C Cocoa menu-bar host app source.

    Runs a real `NSApplication` run loop with an `NSStatusBar` menu bar item and
    spawns `scripts/bg_vm_executor.py` as a child `NSTask` so macOS LaunchServices
    never marks `BGExecutor.app` as "Not Responding" and `BGExecutor.app` stays
    the TCC Responsible Process for Accessibility and Screen Recording grants.
    """
    return f'''#import <Cocoa/Cocoa.h>
#import <ApplicationServices/ApplicationServices.h>
#import <CoreGraphics/CoreGraphics.h>
#import <errno.h>
#import <fcntl.h>
#import <math.h>
#import <signal.h>
#import <string.h>
#import <sys/socket.h>
#import <sys/stat.h>
#import <sys/un.h>
#import <unistd.h>

static BOOL bg_write_all(int fd, const uint8_t *bytes, size_t len) {{
    size_t sent = 0;
    while (sent < len) {{
        ssize_t n = write(fd, bytes + sent, len - sent);
        if (n < 0) {{
            if (errno == EINTR) {{
                continue;
            }}
            return NO;
        }}
        if (n == 0) {{
            return NO;
        }}
        sent += (size_t)n;
    }}
    return YES;
}}

@interface BGExecutorAppDelegate : NSObject <NSApplicationDelegate, NSMenuDelegate>
@property (nonatomic, copy) NSString *pythonPath;
@property (nonatomic, copy) NSString *scriptPath;
@property (nonatomic, copy) NSString *repoRoot;
@property (nonatomic, copy) NSString *host;
@property (nonatomic, copy) NSString *port;
@property (nonatomic, copy) NSString *logPath;
@property (nonatomic, copy) NSString *nativeSocketPath;
@property (nonatomic, assign) int nativeServerFd;
@property (nonatomic, assign) BOOL nativeServerRunning;
@property (nonatomic, strong) dispatch_queue_t nativeAcceptQueue;
@property (nonatomic, strong) dispatch_queue_t nativeClientQueue;
@property (nonatomic, strong) NSArray<NSString *> *extraArgs;
@property (nonatomic, strong) NSStatusItem *statusItem;
@property (nonatomic, strong) NSMenuItem *statusHeaderItem;
@property (nonatomic, strong) NSMenuItem *permissionsItem;
@property (nonatomic, strong) NSTask *executorTask;
@property (nonatomic, strong) NSFileHandle *logFileHandle;
@property (nonatomic, strong) NSTimer *refreshTimer;
@property (nonatomic, strong) dispatch_source_t sigtermSource;
@property (nonatomic, strong) dispatch_source_t sigintSource;
- (instancetype)initWithArgc:(int)argc
                        argv:(const char * _Nonnull const * _Nonnull)argv;
@end

@implementation BGExecutorAppDelegate

- (instancetype)initWithArgc:(int)argc
                        argv:(const char * _Nonnull const * _Nonnull)argv {{
    self = [super init];
    if (self != nil) {{
        _pythonPath = @"{_c_escape(python_path)}";
        _scriptPath = @"{_c_escape(script_path)}";
        _repoRoot = @"{_c_escape(repo_root)}";
        _host = @"{_c_escape(default_host)}";
        _port = @"{int(default_port)}";
        _logPath = @"{_c_escape(log_path)}";
        _nativeServerFd = -1;
        _nativeServerRunning = NO;

        NSMutableArray<NSString *> *extra = [NSMutableArray array];
        for (int i = 1; i < argc; ++i) {{
            if (argv[i] == NULL) {{
                continue;
            }}
            NSString *arg = [NSString stringWithUTF8String:argv[i]];
            if (arg == nil || [arg hasPrefix:@"-psn_"]) {{
                continue;
            }}
            if ([arg isEqualToString:@"--host"]
                && (i + 1) < argc
                && argv[i + 1] != NULL) {{
                NSString *val = [NSString stringWithUTF8String:argv[++i]];
                if (val != nil && val.length > 0) {{
                    _host = val;
                }}
                continue;
            }}
            if ([arg isEqualToString:@"--port"]
                && (i + 1) < argc
                && argv[i + 1] != NULL) {{
                NSString *val = [NSString stringWithUTF8String:argv[++i]];
                if (val != nil && val.length > 0) {{
                    _port = val;
                }}
                continue;
            }}
            if ([arg isEqualToString:@"--log-path"]
                && (i + 1) < argc
                && argv[i + 1] != NULL) {{
                NSString *val = [NSString stringWithUTF8String:argv[++i]];
                if (val != nil && val.length > 0) {{
                    _logPath = val;
                }}
                continue;
            }}
            [extra addObject:arg];
        }}
        _extraArgs = [extra copy];
    }}
    return self;
}}

- (void)setupStatusBarMenu {{
    NSStatusBar *bar = [NSStatusBar systemStatusBar];
    self.statusItem = [bar statusItemWithLength:NSVariableStatusItemLength];
    if (self.statusItem.button != nil) {{
        self.statusItem.button.title = @"BG";
        self.statusItem.button.toolTip = @"BGExecutor — Battlegrounds RL Executor";
    }}

    NSMenu *menu = [[NSMenu alloc] initWithTitle:@"BGExecutor"];
    menu.autoenablesItems = NO;
    menu.delegate = self;

    self.statusHeaderItem = [[NSMenuItem alloc] initWithTitle:@"BGExecutor"
                                                       action:nil
                                                keyEquivalent:@""];
    self.statusHeaderItem.enabled = NO;
    [menu addItem:self.statusHeaderItem];

    self.permissionsItem = [[NSMenuItem alloc] initWithTitle:@"Permissions: Checking..."
                                                      action:nil
                                               keyEquivalent:@""];
    self.permissionsItem.enabled = NO;
    [menu addItem:self.permissionsItem];

    [menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem *axItem = [[NSMenuItem alloc]
        initWithTitle:@"Request Accessibility Permission..."
               action:@selector(requestAccessibilityPermission:)
        keyEquivalent:@""];
    axItem.target = self;
    [menu addItem:axItem];

    NSMenuItem *screenItem = [[NSMenuItem alloc]
        initWithTitle:@"Request Screen Recording Permission..."
               action:@selector(requestScreenRecordingPermission:)
        keyEquivalent:@""];
    screenItem.target = self;
    [menu addItem:screenItem];

    [menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem *restartItem = [[NSMenuItem alloc]
        initWithTitle:@"Restart Executor"
               action:@selector(restartExecutor:)
        keyEquivalent:@"r"];
    restartItem.target = self;
    [menu addItem:restartItem];

    NSMenuItem *quitItem = [[NSMenuItem alloc]
        initWithTitle:@"Quit BGExecutor"
               action:@selector(quitApp:)
        keyEquivalent:@"q"];
    quitItem.target = self;
    [menu addItem:quitItem];

    self.statusItem.menu = menu;
}}

- (void)refreshStatusUI {{
    BOOL running = (self.executorTask != nil && self.executorTask.isRunning);
    BOOL axTrusted = AXIsProcessTrusted() ? YES : NO;
    BOOL screenTrusted = CGPreflightScreenCaptureAccess() ? YES : NO;

    if (self.statusItem.button != nil) {{
        self.statusItem.button.title = running ? @"BG ●" : @"BG";
    }}

    if (running) {{
        self.statusHeaderItem.title = [NSString stringWithFormat:
            @"BGExecutor (%@:%@) — Running (PID %d)",
            self.host, self.port, self.executorTask.processIdentifier];
    }} else {{
        self.statusHeaderItem.title = [NSString stringWithFormat:
            @"BGExecutor (%@:%@) — Stopped",
            self.host, self.port];
    }}

    self.permissionsItem.title = [NSString stringWithFormat:
        @"Accessibility: %@ | Screen Recording: %@",
        axTrusted ? @"OK" : @"Missing",
        screenTrusted ? @"OK" : @"Missing"];
}}

- (void)stopExecutorTask {{
    NSTask *task = self.executorTask;
    self.executorTask = nil;
    if (task != nil && task.isRunning) {{
        task.terminationHandler = nil;
        [task terminate];
        for (int i = 0; i < 30 && task.isRunning; ++i) {{
            usleep(50000);
        }}
        if (task.isRunning) {{
            kill(task.processIdentifier, SIGKILL);
            [task waitUntilExit];
        }}
    }}
    self.logFileHandle = nil;
}}

- (NSDictionary *)handleNativeBridgeRequestData:(NSData *)lineData {{
    NSError *jsonErr = nil;
    id obj = [NSJSONSerialization JSONObjectWithData:lineData
                                             options:0
                                               error:&jsonErr];
    if (jsonErr != nil || ![obj isKindOfClass:[NSDictionary class]]) {{
        return @{{@"ok": @NO, @"error": @"invalid json"}};
    }}
    NSDictionary *req = (NSDictionary *)obj;
    id opObj = req[@"op"];
    if (![opObj isKindOfClass:[NSString class]]) {{
        return @{{@"ok": @NO, @"error": @"missing op"}};
    }}
    NSString *op = (NSString *)opObj;
    if ([op isEqualToString:@"health"]) {{
        BOOL axTrusted = AXIsProcessTrusted() ? YES : NO;
        BOOL screenTrusted = CGPreflightScreenCaptureAccess() ? YES : NO;
        return @{{
            @"ok": @YES,
            @"accessibility_trusted": @(axTrusted),
            @"screen_recording_ready": @(screenTrusted),
        }};
    }}
    if ([op isEqualToString:@"post"]) {{
        id eventObj = req[@"event"];
        id xObj = req[@"x"];
        id yObj = req[@"y"];
        if (![eventObj isKindOfClass:[NSString class]]
            || ![xObj isKindOfClass:[NSNumber class]]
            || ![yObj isKindOfClass:[NSNumber class]]) {{
            return @{{@"ok": @NO, @"error": @"post requires event, x, y"}};
        }}
        NSString *eventName = (NSString *)eventObj;
        CGEventType cgType = kCGEventNull;
        if ([eventName isEqualToString:@"move"]) {{
            cgType = kCGEventMouseMoved;
        }} else if ([eventName isEqualToString:@"down"]) {{
            cgType = kCGEventLeftMouseDown;
        }} else if ([eventName isEqualToString:@"drag"]) {{
            cgType = kCGEventLeftMouseDragged;
        }} else if ([eventName isEqualToString:@"up"]) {{
            cgType = kCGEventLeftMouseUp;
        }} else {{
            return @{{@"ok": @NO, @"error": @"unknown event"}};
        }}
        double x = [(NSNumber *)xObj doubleValue];
        double y = [(NSNumber *)yObj doubleValue];
        if (!isfinite(x) || !isfinite(y)) {{
            return @{{@"ok": @NO, @"error": @"non-finite coordinates"}};
        }}
        CGEventRef ev = CGEventCreateMouseEvent(
            NULL,
            cgType,
            CGPointMake((CGFloat)x, (CGFloat)y),
            kCGMouseButtonLeft
        );
        if (ev == NULL) {{
            return @{{@"ok": @NO, @"error": @"CGEventCreateMouseEvent failed"}};
        }}
        CGEventPost(kCGHIDEventTap, ev);
        CFRelease(ev);
        return @{{@"ok": @YES}};
    }}
    return @{{@"ok": @NO, @"error": @"unknown op"}};
}}

- (void)handleNativeClientFd:(int)clientFd {{
    int one = 1;
    (void)setsockopt(clientFd, SOL_SOCKET, SO_NOSIGPIPE, &one, (socklen_t)sizeof(one));
    (void)fcntl(clientFd, F_SETFD, FD_CLOEXEC);

    NSMutableData *buffer = [NSMutableData data];
    uint8_t chunk[4096];
    const uint8_t newline = '\\n';

    while (YES) {{
        ssize_t n = read(clientFd, chunk, sizeof(chunk));
        if (n < 0) {{
            if (errno == EINTR) {{
                continue;
            }}
            break;
        }}
        if (n == 0) {{
            break;
        }}
        [buffer appendBytes:chunk length:(NSUInteger)n];
        if (buffer.length > 65536) {{
            break;
        }}

        while (YES) {{
            const uint8_t *rawBytes = (const uint8_t *)buffer.bytes;
            const void *nlPtr = memchr(rawBytes, '\\n', buffer.length);
            if (nlPtr == NULL) {{
                break;
            }}
            NSUInteger lineLen = (NSUInteger)((const uint8_t *)nlPtr - rawBytes);
            NSData *lineData = [NSData dataWithBytes:rawBytes length:lineLen];
            [buffer replaceBytesInRange:NSMakeRange(0, lineLen + 1)
                              withBytes:NULL
                                 length:0];
            if (lineLen == 0) {{
                continue;
            }}
            BOOL writeOk = NO;
            @autoreleasepool {{
                NSDictionary *resp = [self handleNativeBridgeRequestData:lineData];
                NSError *serErr = nil;
                NSData *jsonData = [NSJSONSerialization dataWithJSONObject:resp
                                                                   options:0
                                                                     error:&serErr];
                if (jsonData == nil || serErr != nil) {{
                    const char *fallback =
                        "{{\\"ok\\":false,\\"error\\":\\"serialize\\"}}\\n";
                    writeOk = bg_write_all(
                        clientFd,
                        (const uint8_t *)fallback,
                        strlen(fallback)
                    );
                }} else {{
                    NSMutableData *outData = [NSMutableData dataWithData:jsonData];
                    [outData appendBytes:&newline length:1];
                    writeOk = bg_write_all(
                        clientFd,
                        (const uint8_t *)outData.bytes,
                        outData.length
                    );
                }}
            }}
            if (!writeOk) {{
                close(clientFd);
                return;
            }}
        }}
    }}
    close(clientFd);
}}

- (BOOL)startNativeBridgeServer {{
    if (self.nativeServerFd >= 0 && self.nativeServerRunning) {{
        return YES;
    }}
    NSString *sockPath = [NSString stringWithFormat:
        @"/tmp/bg-executor-native-%d.sock", (int)getpid()];
    const char *sockPathC = [sockPath fileSystemRepresentation];
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    if (sockPathC == NULL || strlen(sockPathC) >= sizeof(addr.sun_path)) {{
        NSLog(@"BGExecutor native bridge socket path too long: %@", sockPath);
        return NO;
    }}
    unlink(sockPathC);

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {{
        NSLog(@"BGExecutor native bridge socket() failed: %s", strerror(errno));
        return NO;
    }}
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);

    addr.sun_family = AF_UNIX;
    strlcpy(addr.sun_path, sockPathC, sizeof(addr.sun_path));
    if (bind(fd, (struct sockaddr *)&addr, (socklen_t)sizeof(addr)) != 0) {{
        NSLog(@"BGExecutor native bridge bind() failed: %s", strerror(errno));
        close(fd);
        return NO;
    }}
    if (chmod(sockPathC, 0600) != 0) {{
        NSLog(@"BGExecutor native bridge chmod(0600) failed: %s", strerror(errno));
        close(fd);
        unlink(sockPathC);
        return NO;
    }}
    if (listen(fd, 16) != 0) {{
        NSLog(@"BGExecutor native bridge listen() failed: %s", strerror(errno));
        close(fd);
        unlink(sockPathC);
        return NO;
    }}

    self.nativeSocketPath = sockPath;
    self.nativeServerFd = fd;
    self.nativeServerRunning = YES;
    if (self.nativeAcceptQueue == nil) {{
        self.nativeAcceptQueue = dispatch_queue_create(
            "tech.cormick.bg-executor.native-accept", DISPATCH_QUEUE_SERIAL);
    }}
    if (self.nativeClientQueue == nil) {{
        self.nativeClientQueue = dispatch_queue_create(
            "tech.cormick.bg-executor.native-client", DISPATCH_QUEUE_CONCURRENT);
    }}

    __weak typeof(self) weakSelf = self;
    dispatch_async(self.nativeAcceptQueue, ^{{
        while (YES) {{
            __strong typeof(weakSelf) strongSelf = weakSelf;
            if (strongSelf == nil || !strongSelf.nativeServerRunning) {{
                break;
            }}
            int serverFd = strongSelf.nativeServerFd;
            if (serverFd < 0) {{
                break;
            }}
            int clientFd = accept(serverFd, NULL, NULL);
            if (clientFd < 0) {{
                if (errno == EINTR) {{
                    continue;
                }}
                if (!strongSelf.nativeServerRunning) {{
                    break;
                }}
                usleep(20000);
                continue;
            }}
            dispatch_async(strongSelf.nativeClientQueue, ^{{
                @autoreleasepool {{
                    [strongSelf handleNativeClientFd:clientFd];
                }}
            }});
        }}
    }});
    return YES;
}}

- (void)stopNativeBridgeServer {{
    self.nativeServerRunning = NO;
    int fd = self.nativeServerFd;
    self.nativeServerFd = -1;
    if (fd >= 0) {{
        shutdown(fd, SHUT_RDWR);
        close(fd);
    }}
    if (self.nativeSocketPath.length > 0) {{
        unlink([self.nativeSocketPath fileSystemRepresentation]);
        self.nativeSocketPath = nil;
    }}
}}

- (void)launchExecutorTask {{
    [self stopExecutorTask];
    if (self.nativeServerFd < 0 || !self.nativeServerRunning) {{
        [self startNativeBridgeServer];
    }}

    int fd = open([self.logPath fileSystemRepresentation],
                  O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {{
        self.logFileHandle = [[NSFileHandle alloc] initWithFileDescriptor:fd
                                                           closeOnDealloc:YES];
    }} else {{
        self.logFileHandle = nil;
    }}

    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:self.pythonPath];
    task.currentDirectoryURL = [NSURL fileURLWithPath:self.repoRoot];

    NSMutableArray<NSString *> *args = [NSMutableArray arrayWithArray:@[
        self.scriptPath,
        @"--host", self.host,
        @"--port", self.port,
    ]];
    if (self.extraArgs.count > 0) {{
        [args addObjectsFromArray:self.extraArgs];
    }}
    task.arguments = args;

    NSMutableDictionary<NSString *, NSString *> *env =
        [[[NSProcessInfo processInfo] environment] mutableCopy];
    NSString *existingPyPath = env[@"PYTHONPATH"];
    if (existingPyPath != nil && existingPyPath.length > 0) {{
        env[@"PYTHONPATH"] = [NSString stringWithFormat:@"%@:%@",
                              self.repoRoot, existingPyPath];
    }} else {{
        env[@"PYTHONPATH"] = self.repoRoot;
    }}
    env[@"PYTHONUNBUFFERED"] = @"1";
    if (self.nativeSocketPath.length > 0 && self.nativeServerFd >= 0) {{
        env[@"BG_NATIVE_POINTER_SOCK"] = self.nativeSocketPath;
    }}
    task.environment = env;

    if (self.logFileHandle != nil) {{
        task.standardOutput = self.logFileHandle;
        task.standardError = self.logFileHandle;
    }}

    __weak typeof(self) weakSelf = self;
    task.terminationHandler = ^(NSTask *terminatedTask) {{
        dispatch_async(dispatch_get_main_queue(), ^{{
            __strong typeof(weakSelf) strongSelf = weakSelf;
            if (strongSelf == nil) {{
                return;
            }}
            if (strongSelf.executorTask == terminatedTask) {{
                strongSelf.executorTask = nil;
            }}
            [strongSelf refreshStatusUI];
        }});
    }};

    NSError *launchError = nil;
    if ([task launchAndReturnError:&launchError]) {{
        self.executorTask = task;
    }} else {{
        NSLog(@"BGExecutor failed to launch child python process: %@", launchError);
        if (self.logFileHandle != nil) {{
            NSString *msg = [NSString stringWithFormat:
                @"[BGExecutor] launch failed: %@\\n",
                launchError.localizedDescription ?: @"unknown error"];
            NSData *data = [msg dataUsingEncoding:NSUTF8StringEncoding];
            if (data != nil) {{
                NSError *writeErr = nil;
                [self.logFileHandle writeData:data error:&writeErr];
            }}
        }}
        self.executorTask = nil;
    }}
    [self refreshStatusUI];
}}

- (void)installSignalHandlers {{
    signal(SIGPIPE, SIG_IGN);
    signal(SIGTERM, SIG_IGN);
    signal(SIGINT, SIG_IGN);

    __weak typeof(self) weakSelf = self;
    self.sigtermSource = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_SIGNAL, SIGTERM, 0, dispatch_get_main_queue());
    dispatch_source_set_event_handler(self.sigtermSource, ^{{
        __strong typeof(weakSelf) strongSelf = weakSelf;
        [strongSelf stopExecutorTask];
        [strongSelf stopNativeBridgeServer];
        [NSApp terminate:nil];
    }});
    dispatch_resume(self.sigtermSource);

    self.sigintSource = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_SIGNAL, SIGINT, 0, dispatch_get_main_queue());
    dispatch_source_set_event_handler(self.sigintSource, ^{{
        __strong typeof(weakSelf) strongSelf = weakSelf;
        [strongSelf stopExecutorTask];
        [strongSelf stopNativeBridgeServer];
        [NSApp terminate:nil];
    }});
    dispatch_resume(self.sigintSource);
}}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {{
    (void)notification;
    [self installSignalHandlers];
    [self setupStatusBarMenu];
    [self startNativeBridgeServer];
    [self launchExecutorTask];
    self.refreshTimer = [NSTimer scheduledTimerWithTimeInterval:5.0
                                                         target:self
                                                       selector:@selector(refreshStatusUI)
                                                       userInfo:nil
                                                        repeats:YES];
}}

- (BOOL)applicationShouldHandleReopen:(NSApplication *)sender
                    hasVisibleWindows:(BOOL)flag {{
    (void)sender;
    (void)flag;
    [self refreshStatusUI];
    return NO;
}}

- (void)applicationWillTerminate:(NSNotification *)notification {{
    (void)notification;
    [self.refreshTimer invalidate];
    self.refreshTimer = nil;
    [self stopExecutorTask];
    [self stopNativeBridgeServer];
}}

- (void)menuWillOpen:(NSMenu *)menu {{
    (void)menu;
    [self refreshStatusUI];
}}

- (void)requestAccessibilityPermission:(id)sender {{
    (void)sender;
    NSDictionary *options = @{{(__bridge id)kAXTrustedCheckOptionPrompt: @YES}};
    (void)AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)options);
    [self refreshStatusUI];
    [self performSelector:@selector(refreshStatusUI) withObject:nil afterDelay:1.0];
}}

- (void)requestScreenRecordingPermission:(id)sender {{
    (void)sender;
    (void)CGRequestScreenCaptureAccess();
    [self refreshStatusUI];
    [self performSelector:@selector(refreshStatusUI) withObject:nil afterDelay:1.0];
}}

- (void)restartExecutor:(id)sender {{
    (void)sender;
    [self stopExecutorTask];
    [self launchExecutorTask];
    [self refreshStatusUI];
}}

- (void)quitApp:(id)sender {{
    (void)sender;
    [self stopExecutorTask];
    [self stopNativeBridgeServer];
    [NSApp terminate:nil];
}}

@end

int main(int argc, const char *argv[]) {{
    @autoreleasepool {{
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
        BGExecutorAppDelegate *delegate =
            [[BGExecutorAppDelegate alloc] initWithArgc:argc argv:argv];
        [app setDelegate:delegate];
        [app run];
    }}
    return 0;
}}
'''


def _render_c_stub(
    *,
    python_path: str,
    script_path: str,
    repo_root: str,
    default_host: str,
    default_port: int,
) -> str:
    return f'''#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {{
    const char *python_path = "{_c_escape(python_path)}";
    const char *script_path = "{_c_escape(script_path)}";
    const char *repo_root = "{_c_escape(repo_root)}";
    const char *default_host = "{_c_escape(default_host)}";
    const char *default_port = "{int(default_port)}";

    const char *existing_pypath = getenv("PYTHONPATH");
    if (existing_pypath && existing_pypath[0] != '\\0') {{
        size_t len = strlen(repo_root) + 1 + strlen(existing_pypath) + 1;
        char *combined = (char *)malloc(len);
        if (combined) {{
            snprintf(combined, len, "%s:%s", repo_root, existing_pypath);
            setenv("PYTHONPATH", combined, 1);
            free(combined);
        }}
    }} else {{
        setenv("PYTHONPATH", repo_root, 1);
    }}

    /* Forward extra CLI args while supplying default host/port */
    int extra = (argc > 1) ? (argc - 1) : 0;
    char **exec_argv = (char **)calloc((size_t)(7 + extra), sizeof(char *));
    if (!exec_argv) {{
        perror("calloc");
        return 1;
    }}
    int idx = 0;
    exec_argv[idx++] = (char *)python_path;
    exec_argv[idx++] = (char *)script_path;
    exec_argv[idx++] = "--host";
    exec_argv[idx++] = (char *)default_host;
    exec_argv[idx++] = "--port";
    exec_argv[idx++] = (char *)default_port;
    for (int i = 1; i < argc; ++i) {{
        exec_argv[idx++] = argv[i];
    }}
    exec_argv[idx] = NULL;

    execv(python_path, exec_argv);
    perror("execv BGExecutor python failed");
    free(exec_argv);
    return 127;
}}
'''


def _render_shell_stub(
    *,
    python_path: str,
    script_path: str,
    repo_root: str,
    default_host: str,
    default_port: int,
) -> str:
    return (
        "#!/bin/sh\n"
        "set -eu\n"
        f'export PYTHONPATH="{repo_root}:${{PYTHONPATH:-}}"\n'
        f'exec "{python_path}" "{script_path}" '
        f'--host "{default_host}" --port "{int(default_port)}" "$@"\n'
    )


def build_info_plist(
    *,
    app_name: str = DEFAULT_APP_NAME,
    bundle_id: str = DEFAULT_BUNDLE_ID,
    version: str = "1.0.0",
) -> dict[str, Any]:
    """Build the Info.plist dictionary for `BGExecutor.app`."""
    return {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleExecutable": app_name,
        "CFBundleIdentifier": bundle_id,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": app_name,
        "CFBundleDisplayName": app_name,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": version,
        "LSMinimumSystemVersion": "13.0",
        "LSUIElement": True,
        "NSHighResolutionCapable": True,
        "NSScreenCaptureUsageDescription": (
            "BGExecutor captures Hearthstone window frames for Battlegrounds RL "
            "full-duplex perception."
        ),
        "NSAppleEventsUsageDescription": (
            "BGExecutor dispatches pointer clicks and drags to Hearthstone during "
            "Battlegrounds RL rollouts."
        ),
    }


def _is_macho_binary(path: Path) -> bool:
    try:
        magic = path.read_bytes()[:4]
    except OSError:
        return False
    return magic in {
        b"\xcf\xfa\xed\xfe",  # MH_MAGIC_64 (little-endian)
        b"\xfe\xed\xfa\xcf",  # MH_CIGAM_64
        b"\xce\xfa\xed\xfe",  # MH_MAGIC
        b"\xca\xfe\xba\xbe",  # FAT_MAGIC
    }


def build_bg_executor_app(
    out_path: Path,
    *,
    python_path: Path | None = None,
    script_path: Path | None = None,
    repo_root: Path | None = None,
    bundle_id: str = DEFAULT_BUNDLE_ID,
    app_name: str = DEFAULT_APP_NAME,
    host: str = "127.0.0.1",
    port: int = 8765,
    log_path: str = DEFAULT_LOG_PATH,
    use_shell_stub: bool = False,
    codesign: bool = True,
) -> dict[str, Any]:
    """Generate a standalone macOS `.app` bundle for `bg_vm_executor.py`."""
    resolved_root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[1]
    )
    resolved_script = (
        Path(script_path).resolve()
        if script_path is not None
        else (resolved_root / "scripts" / "bg_vm_executor.py").resolve()
    )
    if python_path is not None:
        resolved_python = Path(python_path)
    elif DEFAULT_VENV_PYTHON.exists():
        resolved_python = DEFAULT_VENV_PYTHON
    else:
        resolved_python = Path(sys.executable)

    app_dir = Path(out_path).resolve()
    contents_dir = app_dir / "Contents"
    macos_dir = contents_dir / "MacOS"
    resources_dir = contents_dir / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    plist_path = contents_dir / "Info.plist"
    plist_data = build_info_plist(app_name=app_name, bundle_id=bundle_id)
    plist_path.write_bytes(plistlib.dumps(plist_data, fmt=plistlib.FMT_XML))

    pkginfo_path = contents_dir / "PkgInfo"
    pkginfo_path.write_text("APPL????", encoding="utf-8")

    executable_path = macos_dir / app_name
    clang = None if use_shell_stub else shutil.which("clang")
    compiled_macho = False
    compiled_cocoa = False

    if clang and sys.platform == "darwin":
        objc_source = _render_objc_cocoa_host(
            python_path=str(resolved_python),
            script_path=str(resolved_script),
            repo_root=str(resolved_root),
            default_host=host,
            default_port=port,
            log_path=str(log_path),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            src_file = Path(tmpdir) / "bg_executor_host.m"
            src_file.write_text(objc_source, encoding="utf-8")
            proc = subprocess.run(
                [
                    clang,
                    "-O2",
                    "-fobjc-arc",
                    "-Wall",
                    "-Wextra",
                    "-framework",
                    "Cocoa",
                    "-framework",
                    "ApplicationServices",
                    "-framework",
                    "CoreGraphics",
                    str(src_file),
                    "-o",
                    str(executable_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and executable_path.is_file():
                compiled_macho = _is_macho_binary(executable_path)
                compiled_cocoa = compiled_macho

    if clang and not compiled_macho:
        c_source = _render_c_stub(
            python_path=str(resolved_python),
            script_path=str(resolved_script),
            repo_root=str(resolved_root),
            default_host=host,
            default_port=port,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            src_file = Path(tmpdir) / "bg_executor_stub.c"
            src_file.write_text(c_source, encoding="utf-8")
            proc = subprocess.run(
                [
                    clang,
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    str(src_file),
                    "-o",
                    str(executable_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and executable_path.is_file():
                compiled_macho = _is_macho_binary(executable_path)

    if not compiled_macho:
        shell_stub = _render_shell_stub(
            python_path=str(resolved_python),
            script_path=str(resolved_script),
            repo_root=str(resolved_root),
            default_host=host,
            default_port=port,
        )
        executable_path.write_text(shell_stub, encoding="utf-8")

    # Ensure executable bit is set
    mode = executable_path.stat().st_mode
    executable_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    signed = False
    if codesign and sys.platform == "darwin" and shutil.which("codesign"):
        sign_proc = subprocess.run(
            ["codesign", "--force", "--deep", "--sign", "-", str(app_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        signed = sign_proc.returncode == 0

    return {
        "ok": True,
        "app_path": str(app_dir),
        "info_plist": str(plist_path),
        "executable": str(executable_path),
        "bundle_id": bundle_id,
        "is_macho": compiled_macho,
        "cocoa_host": compiled_cocoa,
        "signed": signed,
        "python_path": str(resolved_python),
        "script_path": str(resolved_script),
        "host": host,
        "port": int(port),
        "log_path": str(log_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Destination path for BGExecutor.app",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=None,
        help="Python interpreter path (defaults to repo .venv or sys.executable)",
    )
    parser.add_argument(
        "--script",
        type=Path,
        default=None,
        help="Path to scripts/bg_vm_executor.py",
    )
    parser.add_argument("--bundle-id", default=DEFAULT_BUNDLE_ID)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--log-path",
        default=DEFAULT_LOG_PATH,
        help="Stdout/stderr log file path for the child bg_vm_executor.py process",
    )
    parser.add_argument(
        "--use-shell-stub",
        action="store_true",
        help="Emit a shell launcher instead of compiling a Mach-O host binary",
    )
    parser.add_argument(
        "--no-codesign",
        action="store_true",
        help="Skip ad-hoc codesign on macOS",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = build_bg_executor_app(
        args.out,
        python_path=args.python,
        script_path=args.script,
        bundle_id=args.bundle_id,
        host=args.host,
        port=args.port,
        log_path=args.log_path,
        use_shell_stub=args.use_shell_stub,
        codesign=not args.no_codesign,
    )
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
