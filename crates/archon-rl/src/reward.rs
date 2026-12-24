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
