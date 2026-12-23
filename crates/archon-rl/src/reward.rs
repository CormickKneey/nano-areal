//! Verifiable rewards, computed in-process from the decoded completion (an
//! agent never reports its own reward).

use std::collections::BTreeMap;

/// A reward and its components (logged as step-metric means).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scored {
    pub reward: f64,
    pub info: BTreeMap<String, f64>,
}

pub trait Reward: Send + Sync + 'static {
    /// Score `completion` against the task's reference `answer`.
    fn score(&self, answer: &str, completion: &str) -> Scored;
}

impl<F: Fn(&str, &str) -> Scored + Send + Sync + 'static> Reward for F {
    fn score(&self, answer: &str, completion: &str) -> Scored {
        self(answer, completion)
    }
}

/// The content of the last `<answer>...</answer>`, trimmed.
pub fn answer_tag(text: &str) -> Option<&str> {
    let start = text.rfind("<answer>")? + "<answer>".len();
    let end = text[start..].find("</answer>")? + start;
    Some(text[start..end].trim())
}

/// The first number in `s` (`-3`, `4.5`, `12`).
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

/// 1 if the `<answer>` tag holds the reference number (counting tasks
/// such as CLEVR-count), else 0. Without a tag: 0.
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

/// 1 if the `<answer>` tag picks the reference option letter (`A`, `(B)`,
/// `C. text`), else 0 (multiple-choice QA).
#[derive(Clone, Copy, Debug, Default)]
pub struct ChoiceMatch;

/// The option letter `s` names (`A`, `(b)`, `C. text`), uppercased.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answer_tags() {
        assert_eq!(answer_tag("think <answer> 3 </answer>"), Some("3"));
        assert_eq!(answer_tag("<answer>1</answer> then <answer>2</answer>"), Some("2"));
        assert_eq!(answer_tag("<answer>open"), None);
        assert_eq!(answer_tag("no tag"), None);
    }

    #[test]
    fn numbers() {
        let r = |c: &str| NumberMatch.score("3", c).reward;
        assert_eq!(r("<answer>3</answer>"), 1.0);
        assert_eq!(r("<answer>There are 3 objects.</answer>"), 1.0);
        assert_eq!(r("<answer>3.0</answer>"), 1.0);
        assert_eq!(r("<answer>4</answer>"), 0.0);
        assert_eq!(r("3"), 0.0);
        assert_eq!(r("<answer>-3</answer>"), 0.0);
        assert_eq!(NumberMatch.score("3", "<answer>x</answer>").info["formatted"], 1.0);
        assert_eq!(first_number("v1.2.3"), Some(1.2));
        assert_eq!(first_number("12."), Some(12.0));
    }

    #[test]
    fn choices() {
        let r = |c: &str| ChoiceMatch.score("B", c).reward;
        assert_eq!(r("<answer>B</answer>"), 1.0);
        assert_eq!(r("<answer>(b)</answer>"), 1.0);
        assert_eq!(r("<answer>B. a dog barking</answer>"), 1.0);
        assert_eq!(r("<answer>Because</answer>"), 0.0);
        assert_eq!(r("<answer>C</answer>"), 0.0);
    }
}
