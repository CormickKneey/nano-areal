use archon_rl::{ChoiceMatch, NumberMatch, Reward, Scored, answer_tag, choice_letter};

#[track_caller]
fn assert_scored(scored: Scored, correct: bool, formatted: bool) {
    let flag = |b: bool| f64::from(u8::from(b));
    assert_eq!(scored.reward, flag(correct));
    assert_eq!(scored.info.len(), 2);
    assert_eq!((scored.info["correct"], scored.info["formatted"]), (flag(correct), flag(formatted)));
}

#[test]
fn answer_tag_is_the_trimmed_content_of_the_last_opened_tag() {
    let cases = [
        ("think <answer> 3 </answer>", Some("3")),
        ("<answer>1</answer> then <answer>2</answer>", Some("2")),
        ("<answer></answer>", Some("")),
        ("<answer>\n  a b \t</answer> trailing", Some("a b")),
        ("<answer>1</answer> then <answer>open", None),
        ("<answer>open", None),
        ("</answer><answer>", None),
        ("no tag", None),
        ("", None),
    ];
    for (text, want) in cases {
        assert_eq!(answer_tag(text), want, "{text:?}");
    }
}

#[test]
fn number_match_compares_the_first_number_of_answer_and_tag() {
    let cases = [
        ("3", "<answer>3</answer>", true, true),
        ("3", "<answer>There are 3 objects.</answer>", true, true),
        ("3", "<answer>3.0</answer>", true, true),
        ("3", "<answer>3 or 4</answer>", true, true),
        ("3", "<answer>4</answer>", false, true),
        ("3", "<answer>-3</answer>", false, true),
        ("-3", "<answer>minus -3</answer>", true, true),
        ("3", "<answer>x</answer>", false, true),
        ("3", "<answer></answer>", false, true),
        ("3", "3", false, false),
        ("3", "<answer>4</answer> <answer>3</answer>", true, true),
        ("1.2", "<answer>v1.2.3</answer>", true, true),
        ("12", "<answer>12.</answer>", true, true),
        ("12", "<answer>12.5</answer>", false, true),
        ("0.5", "<answer>.5</answer>", false, true),
        ("The answer is 7", "<answer>7 apples</answer>", true, true),
        ("none", "<answer>none</answer>", false, true),
    ];
    for (answer, completion, correct, formatted) in cases {
        let scored = NumberMatch.score(answer, completion);
        assert_eq!(scored.reward, f64::from(u8::from(correct)), "{answer:?} vs {completion:?}");
        assert_scored(scored, correct, formatted);
    }
}

#[test]
fn choice_letter_is_a_standalone_leading_letter() {
    let cases = [
        ("B", Some('B')),
        ("b", Some('B')),
        ("(b)", Some('B')),
        ("[C] dog", Some('C')),
        ("  D. a dog barking", Some('D')),
        ("A,", Some('A')),
        ("Because", None),
        ("B2", None),
        ("1", None),
        ("é", None),
        ("", None),
        ("()", None),
    ];
    for (text, want) in cases {
        assert_eq!(choice_letter(text), want, "{text:?}");
    }
}

#[test]
fn choice_match_compares_the_choice_letters_of_answer_and_tag() {
    let cases = [
        ("B", "<answer>B</answer>", true, true),
        ("B", "<answer>(b)</answer>", true, true),
        ("B", "<answer>B. a dog barking</answer>", true, true),
        ("(B) a dog", "<answer>b</answer>", true, true),
        ("B", "<answer>Because</answer>", false, true),
        ("B", "<answer>C</answer>", false, true),
        ("B", "B", false, false),
        ("Because", "<answer>Because</answer>", false, true),
    ];
    for (answer, completion, correct, formatted) in cases {
        assert_scored(ChoiceMatch.score(answer, completion), correct, formatted);
    }
}

#[test]
fn closures_are_rewards() {
    let exact = |answer: &str, completion: &str| Scored {
        reward: f64::from(u8::from(answer == completion)),
        ..Default::default()
    };
    let boxed: Box<dyn Reward> = Box::new(exact);
    assert_eq!(boxed.score("a", "a").reward, 1.0);
    assert_eq!(boxed.score("a", "b"), Scored::default());
}
