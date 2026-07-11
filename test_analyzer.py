import logging
from local_analyzer import analyze

logging.basicConfig(level=logging.WARNING)

CASES = [
    # English basic
    ("He reads three books.", {"He": "主语", "reads": "谓语", "books": "宾语"}),
    ("She quickly finished her homework.", {"She": "主语", "quickly": "状语", "finished": "谓语", "homework": "宾语"}),
    ("I gave him a book yesterday.", {"I": "主语", "gave": "谓语", "him": "宾语", "book": "宾语", "yesterday": "状语"}),
    # English proper nouns / complex
    ("The building now houses the Sherlock Holmes Museum.", {"building": "主语", "now": "状语", "houses": "谓语", "Sherlock Holmes Museum": "宾语"}),
    ("It was not until the 1930s that the building was constructed.", {"It": "主语", "not": "状语", "until": "状语", "building": "主语", "constructed": "谓语"}),
    ("The man who came here is my uncle.", {"man": "主语", "is": "谓语", "uncle": "宾语", "here": "状语"}),
    ("The window was broken by Tom.", {"window": "主语", "broken": "谓语"}),
    ("To learn English is important.", {"To learn English": "主语", "is": "谓语", "important": "宾语"}),
    ("Danny and Brandon were cut from the baseball team.", {"Danny": "主语", "Brandon": "主语", "cut": "谓语", "from": "状语"}),
    ("Alice, Bob and Charlie came here.", {"Alice": "主语", "Bob": "主语", "Charlie": "主语", "came": "谓语"}),
    # English auxiliaries / modals / progressive
    ("She can swim very fast.", {"She": "主语", "can": "状语", "swim": "谓语", "fast": "状语"}),
    ("They are playing football.", {"They": "主语", "playing": "谓语", "football": "宾语"}),
    ("This is a very interesting book.", {"This": "主语", "is": "谓语", "book": "宾语"}),
    ("I think that he is right.", {"I": "主语", "think": "谓语"}),

    # Chinese basic
    ("他读完了三本书。", {"他": "主语", "读": "谓语", "完": "补语", "三": "定语", "本": "定语", "书": "宾语"}),
    ("美丽的花朵在风中轻轻摇摆。", {"美丽": "定语", "花朵": "主语", "在": "状语", "中": "状语", "轻轻": "状语", "摇摆": "谓语"}),
    ("我昨天给了他一本书。", {"我": "主语", "昨天": "状语", "给": "谓语", "他": "宾语", "一": "定语", "本": "定语", "书": "宾语"}),
    ("我把书看完了。", {"我": "主语", "把": "状语", "书": "宾语", "看": "谓语", "完": "补语"}),
    ("这本书被我看完了。", {"这": "定语", "本": "定语", "书": "主语", "被": "状语", "我": "状语", "看": "谓语", "完": "补语"}),
    ("今天天气很好。", {"今天": "状语", "天气": "主语", "很": "状语", "好": "谓语"}),
    ("小明喜欢吃苹果。", {"小明": "主语", "喜欢": "谓语", "吃": "宾语", "苹果": "宾语"}),
    ("桌子上有一本书。", {"桌子": "状语", "上": "状语", "有": "谓语", "一": "定语", "本": "定语", "书": "宾语"}),
    ("他在家里看书。", {"他": "主语", "在": "状语", "家里": "状语", "看": "谓语", "书": "宾语"}),
    ("我明天去北京。", {"我": "主语", "明天": "状语", "去": "谓语", "北京": "宾语"}),
    ("他被老师批评了。", {"他": "主语", "被": "状语", "老师": "状语", "批评": "谓语"}),
    ("我认为他是对的。", {"我": "主语", "认为": "谓语", "他": "宾语"}),
    # Chinese modals / locative / serial verb
    ("他会游泳。", {"他": "主语", "会": "状语", "游泳": "谓语"}),
    ("我应该去北京。", {"我": "主语", "应该": "状语", "去": "谓语", "北京": "宾语"}),
    ("小鸟在树上唱歌。", {"小鸟": "主语", "在": "状语", "树上": "状语", "唱": "谓语", "歌": "宾语"}),
    ("我把书放在桌子上。", {"我": "主语", "把": "状语", "书": "宾语", "放": "谓语", "在": "状语", "桌子": "状语", "上": "状语"}),
]


def roles_of(result):
    return {r["word"]: r["role"] for r in result}


def main():
    passed = 0
    failed = 0
    for text, expected in CASES:
        result = analyze(text)
        actual = roles_of(result)
        errors = []
        for word, role in expected.items():
            if actual.get(word) != role:
                errors.append(f"  {word!r}: expected {role}, got {actual.get(word)!r}")
        if errors:
            failed += 1
            print(f"FAIL: {text}")
            for e in errors:
                print(e)
            print(f"  full: {actual}")
        else:
            passed += 1
            print(f"PASS: {text}")

    print(f"\n{passed} passed, {failed} failed out of {len(CASES)}")


if __name__ == "__main__":
    main()
