use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scored {
    pub reward: f64,
    pub info: BTreeMap<String, f64>,
}

pub trait Reward: Send + Sync + 'static {
    fn score(&self, answer: &str, completion: &str) -> Scored;
}

impl<F: Fn(&str, &str) -> Scored + Send + Sync + 'static> Reward for F {
    fn score(&self, answer: &str, completion: &str) -> Scored {
        self(answer, completion)
    }
}

pub fn answer_tag(text: &str) -> Option<&str> {
    let start = text.rfind("<answer>")? + "<answer>".len();
    let end = text[start..].find("</answer>")? + start;
    Some(text[start..end].trim())
}

fn first_number(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    let start = b.iter().position(|c| c.is_ascii_digit())?;
    let start = if start > 0 && b[start - 1] == b'-' { start - 1 } else { start };
    let mut end = start + 1;
    let mut dot = false;
    while end < b.len() {
        let fraction = !dot && b[end] == b'.' && b.get(end + 1).is_some_and(u8::is_ascii_digit);
        if !(b[end].is_ascii_digit() || fraction) {
            break;
        }
        dot |= fraction;
        end += 1;
    }
    s[start..end].parse().ok()
}

fn scored(correct: bool, formatted: bool) -> Scored {
    Scored {
        reward: f64::from(u8::from(correct)),
        info: BTreeMap::from([
            ("correct".to_string(), f64::from(u8::from(correct))),
            ("formatted".to_string(), f64::from(u8::from(formatted))),
        ]),
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NumberMatch;

impl Reward for NumberMatch {
    fn score(&self, answer: &str, completion: &str) -> Scored {
        let tag = answer_tag(completion);
        let got = tag.and_then(first_number);
        let want = first_number(answer);
        scored(got.is_some() && got == want, tag.is_some())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ChoiceMatch;

pub fn choice_letter(s: &str) -> Option<char> {
    let s = s.trim().trim_start_matches(['(', '[']);
    let c = s.chars().next()?.to_ascii_uppercase();
    let next = s.chars().nth(1);
    (c.is_ascii_uppercase() && next.is_none_or(|n| !n.is_ascii_alphanumeric())).then_some(c)
}

impl Reward for ChoiceMatch {
    fn score(&self, answer: &str, completion: &str) -> Scored {
        let tag = answer_tag(completion);
        let got = tag.and_then(choice_letter);
        scored(got.is_some() && got == choice_letter(answer), tag.is_some())
    }
}
