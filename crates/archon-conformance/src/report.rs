use std::fmt;

/// `|got - want| <= atol + rtol * |want|`, elementwise.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Tol {
    pub atol: f32,
    pub rtol: f32,
}

impl Tol {
    pub const fn new(atol: f32, rtol: f32) -> Self {
        Self { atol, rtol }
    }

    /// Max absolute error and whether every element is within tolerance.
    /// Non-finite values must match exactly (same infinity / both NaN).
    pub fn compare(&self, got: &[f32], want: &[f32]) -> (f32, bool) {
        if got.len() != want.len() {
            return (f32::INFINITY, false);
        }
        let mut max = 0.0f32;
        let mut ok = true;
        for (&g, &w) in got.iter().zip(want) {
            if !w.is_finite() || !g.is_finite() {
                ok &= (g.is_nan() && w.is_nan()) || g == w;
                continue;
            }
            let e = (g - w).abs();
            max = max.max(e);
            ok &= e <= self.atol + self.rtol * w.abs();
        }
        (max, ok)
    }
}

#[derive(Clone, Debug)]
pub struct Check {
    pub name: String,
    pub max_abs: f32,
    pub tol: Tol,
    /// `None` = passed; otherwise why it failed.
    pub failure: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub subject: String,
    pub checks: Vec<Check>,
}

impl Report {
    pub fn new(subject: impl Into<String>) -> Self {
        Self { subject: subject.into(), checks: Vec::new() }
    }

    pub fn pass(&mut self, name: impl Into<String>, max_abs: f32, tol: Tol) {
        self.checks.push(Check { name: name.into(), max_abs, tol, failure: None });
    }

    pub fn fail(&mut self, name: impl Into<String>, max_abs: f32, tol: Tol, why: impl Into<String>) {
        self.checks.push(Check { name: name.into(), max_abs, tol, failure: Some(why.into()) });
    }

    /// Record a comparison of `got` against `want`.
    pub fn compare(&mut self, name: impl Into<String>, got: &[f32], want: &[f32], tol: Tol) {
        let (max, ok) = tol.compare(got, want);
        if ok {
            self.pass(name, max, tol);
        } else if got.len() != want.len() {
            self.fail(name, max, tol, format!("length {} vs {}", got.len(), want.len()));
        } else {
            self.fail(
                name,
                max,
                tol,
                format!("max |err| {max:.3e} exceeds atol {:.1e} rtol {:.1e}", tol.atol, tol.rtol),
            );
        }
    }

    pub fn failures(&self) -> impl Iterator<Item = &Check> {
        self.checks.iter().filter(|c| c.failure.is_some())
    }

    pub fn is_ok(&self) -> bool {
        self.failures().next().is_none() && !self.checks.is_empty()
    }

    pub fn has_failure(&self, name_contains: &str) -> bool {
        self.failures().any(|c| c.name.contains(name_contains))
    }

    /// One line per check with its max error (for `--nocapture` runs).
    pub fn details(&self) -> String {
        let mut s = format!("{}\n", self.subject);
        for c in &self.checks {
            let mark = if c.failure.is_some() { "FAIL" } else { "ok  " };
            s += &format!("  {mark} {:<52} max|err| {:.3e}\n", c.name, c.max_abs);
        }
        s
    }

    #[track_caller]
    pub fn assert_ok(&self) {
        assert!(self.is_ok(), "{self}");
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let failed = self.failures().count();
        writeln!(f, "{}: {} checks, {failed} failed", self.subject, self.checks.len())?;
        for c in self.failures() {
            writeln!(f, "  FAIL {}: {}", c.name, c.failure.as_deref().unwrap_or(""))?;
        }
        Ok(())
    }
}
