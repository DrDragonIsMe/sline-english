import io
import logging
import os
import re
import shutil
from typing import Any

import jieba
import jieba.posseg as pseg
from PIL import Image

logger = logging.getLogger(__name__)

_tesseract_available: bool | None = None


def _find_tesseract_cmd() -> str | None:
    """Find tesseract binary in common locations."""
    cmd = shutil.which("tesseract")
    if cmd:
        return cmd
    candidates = [
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/usr/bin/tesseract",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def is_ocr_available() -> bool:
    """Check whether Tesseract OCR is installed and usable."""
    global _tesseract_available
    if _tesseract_available is None:
        try:
            import pytesseract

            cmd = _find_tesseract_cmd()
            if cmd:
                pytesseract.pytesseract.tesseract_cmd = cmd
                pytesseract.get_tesseract_version()
                _tesseract_available = True
                logger.info("Tesseract OCR available at %s", cmd)
            else:
                _tesseract_available = False
                logger.warning("Tesseract binary not found")
        except Exception as exc:
            logger.warning("Tesseract OCR not available: %s", exc)
            _tesseract_available = False
    return _tesseract_available


def ocr_image(image_bytes: bytes, mime_type: str = "image/png") -> str:
    """Run local Tesseract OCR on image bytes and return recognized text."""
    if not is_ocr_available():
        raise RuntimeError(
            "Tesseract OCR 未安装。Mac 请先执行：brew install tesseract tesseract-lang"
        )

    import pytesseract

    try:
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        text = pytesseract.image_to_string(image, lang="chi_sim+eng")
        return text.strip()
    except Exception as exc:
        raise RuntimeError(f"OCR 失败：{exc}") from exc


# ---------------------------------------------------------------------------
# English analyzer
# ---------------------------------------------------------------------------

_PRONOUNS = {
    "i", "you", "he", "she", "it", "we", "they",
    "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their",
    "mine", "yours", "hers", "ours", "theirs",
    "myself", "yourself", "himself", "herself", "itself",
    "ourselves", "yourselves", "themselves",
    "this", "that", "these", "those",
}
_POSSESSIVE_PRONOUNS = {"my", "your", "his", "its", "our", "their", "her"}
_ARTICLES = {"a", "an", "the"}
_PREPOSITIONS = {
    "in", "on", "at", "by", "with", "from", "to", "for", "of", "about",
    "into", "onto", "upon", "under", "over", "through", "during", "before",
    "after", "above", "below", "between", "among", "within", "without",
    "against", "toward", "towards", "across", "behind", "beyond", "except",
    "including", "regarding", "like", "near", "off", "past", "round", "since",
    "until", "till",
}
_AUXILIARIES = {
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might",
    "must", "ought", "need", "dare", "used",
}
_MODALS = {"will", "would", "shall", "should", "can", "could", "may", "might", "must"}
# Irregular past participles that do NOT end in -ed/-en and can form passive voice.
_IRREGULAR_PAST_PARTICIPLES = {
    "cut", "put", "set", "shut", "hurt", "let", "hit", "cost", "cast",
    "broadcast", "forecast", "burst", "bit", "bid", "outbid", "underbid",
}
_LINKING_VERBS = {
    "is", "am", "are", "was", "were", "be", "been", "being",
    "seem", "seems", "seemed", "become", "becomes", "became",
    "remain", "remains", "remained", "appear", "appears", "appeared",
    "look", "looks", "looked", "sound", "sounds", "sounded", "feel", "feels", "felt",
    "taste", "tastes", "tasted", "smell", "smells", "smelled", "smelt",
}
_CONJUNCTIONS = {
    "and", "but", "or", "yet", "so", "because", "since", "although", "though",
    "while", "whereas", "if", "unless", "whether", "that", "which", "who",
    "whom", "whose", "what", "when", "where", "why", "how", "however",
    "therefore", "nevertheless", "furthermore", "moreover", "thus", "hence",
    "nonetheless", "than", "as", "only", "also", "both", "either",
    "neither", "nor",
}
_TIME_ADVERBS = {
    "now", "then", "today", "tomorrow", "yesterday", "tonight", "soon",
    "later", "already", "recently", "lately", "finally", "eventually",
    "currently", "formerly", "previously", "originally", "initially",
}
_FREQUENCY_ADVERBS = {
    "always", "usually", "often", "sometimes", "seldom", "rarely", "never",
    "frequently", "occasionally", "constantly", "regularly", "daily",
}
_MANNER_ADVERBS = {
    "quickly", "slowly", "carefully", "easily", "well", "badly", "hard",
    "fast", "early", "late", "suddenly", "quietly", "loudly", "happily",
    "sadly", "slow", "quick", "beautiful", "interesting", "actually",
    "really", "truly", "probably", "possibly", "perhaps", "especially",
    "simply", "completely", "totally", "almost", "nearly", "especially",
}
_COMMON_ADVERBS = _TIME_ADVERBS | _FREQUENCY_ADVERBS | _MANNER_ADVERBS | {
    "very", "too", "so", "quite", "rather", "almost", "nearly", "just",
    "only", "even", "also", "still", "yet", "already", "here", "there",
    "everywhere", "somewhere", "anywhere", "however", "therefore", "thus",
    "not", "no", "neither", "nor", "notwithstanding", "indeed", "instead",
    "otherwise", "meanwhile", "besides", "further", "additionally",
}
# Negation words that should be tagged as adverbs, not conjunctions.
_NEGATION_ADVERBS = {"not", "no", "never", "n't", "nt"}

# Common short adjectives that would otherwise be mis-tagged as nouns.
_SHORT_ADJECTIVES = {
    "good", "bad", "new", "old", "big", "small", "high", "low", "long", "short",
    "great", "little", "own", "last", "late", "early", "other", "right", "left",
    "same", "different", "young", "red", "green", "blue", "black", "white",
    "yellow", "brown", "gray", "grey", "pink", "orange", "purple", "dark", "light",
    "hot", "cold", "warm", "cool", "clean", "dry", "full", "empty", "open", "close",
    "fast", "slow", "hard", "soft", "loud", "quiet", "safe", "sick", "well",
    "busy", "free", "rich", "poor", "kind", "nice", "fine", "sad", "glad",
    "mad", "angry", "happy", "tall", "fat", "thin", "wide", "deep", "strong",
    "weak", "ill", "dead", "live", "wild", "main", "clear", "sure", "true",
    "real", "whole", "half", "all", "each", "every", "both", "such", "more",
    "most", "less", "least", "many", "much", "few", "several", "various",
}

# Common adjectives ending in -ed that should NOT be treated as verbs.
_ED_ADJECTIVES = {
    "red", "dead", "tired", "bored", "excited", "interested", "surprised",
    "amazed", "confused", "pleased", "worried", "scared", "frightened",
    "satisfied", "disappointed", "embarrassed", "annoyed", "relaxed",
    "exhausted", "thrilled", "delighted", "upset", "ashamed", "proud",
    "famous", "dangerous", "enormous", "fabulous", "gorgeous", "marvelous",
    "nervous", "obvious", "previous", "serious", "various", "curious",
    "delicious", "conscious", "generous", "mysterious", "religious",
    "ridiculous", "spacious", "suspicious", "ambitious", "anxious",
    "cautious", "furious", "infectious", "nutritious", "officious",
    "precious", "vicious", "thoughtful", "careful", "helpful", "hopeful",
    "useful", "beautiful", "wonderful", "successful", "grateful", "faithful",
    "peaceful", "powerful", "skillful", "painful", "shameful", "awful",
    "harmful", "doubtful", "regretful", "respectful", "youthful",
    "learned", "aged", "talented", "gifted", "skilled", "dressed",
    "naked", "wounded", "injured", "killed", "broken", "stolen", "lost",
    "found", "chosen", "frozen", "spoken", "written", "eaten", "driven",
    "ridden", "risen", "shaken", "taken", "fallen", "given", "hidden",
    "known", "seen", "shown", "grown", "thrown", "drawn", "blown",
}

# Common nouns ending in -ic/-ics that should NOT be treated as adjectives.
_IC_NOUNS = {
    "music", "politics", "traffic", "magic", "public", "subject", "object",
    "project", "reject", "perfect", "aspect", "prospect", "suspect",
    "contract", "abstract", "compact", "impact", "district", "arctic",
    "antarctic", "romantic", "dramatic", "academic", "economic", "systemic",
    "athletic", "energetic", "pathetic", "sympathetic", "arithmetic",
    "linguistics", "physics", "mathematics", "statistics", "economics",
    "gymnastics", "acoustics", "optics", "genetics", "dynamics", "mechanics",
    "ethics", "aesthetics", "tics",
}

_COMMON_VERBS = {
    # base / irregular forms
    "be", "have", "do", "say", "get", "make", "go", "know", "take", "see",
    "come", "think", "look", "want", "give", "use", "find", "tell", "ask",
    "work", "seem", "feel", "try", "leave", "call", "keep", "let", "begin",
    "help", "show", "hear", "play", "run", "move", "live", "believe", "bring",
    "happen", "stand", "lose", "pay", "meet", "include", "continue", "set",
    "learn", "change", "lead", "understand", "watch", "follow", "stop",
    "create", "speak", "read", "allow", "add", "spend", "grow", "open", "walk",
    "win", "offer", "remember", "love", "consider", "appear", "buy", "wait",
    "serve", "die", "send", "expect", "build", "stay", "fall", "cut", "reach",
    "kill", "remain", "suggest", "raise", "pass", "sell", "require", "report",
    "decide", "pull", "return", "explain", "carry", "develop", "hope", "drive",
    "break", "receive", "agree", "support", "remove", "describe", "lie",
    "discover", "contain", "establish", "house", "close", "end", "construct",
    "assign", "exist", "finish", "open", "close", "write", "eat", "sit", "put",
    "become", "start", "turn", "sleep", "love", "visit", "play", "study",
    "clean", "cook", "drink", "draw", "jump", "laugh", "listen", "paint",
    "ride", "sing", "swim", "talk", "travel", "visit", "wash", "wish",
    "worry", "answer", "arrive", "belong", "choose", "close", "compare",
    "complain", "complete", "connect", "contain", "continue", "contribute",
    "control", "convert", "convince", "cost", "count", "cover", "crash",
    "crawl", "create", "cross", "cry", "damage", "dance", "dare", "deal",
    "defend", "define", "deliver", "demand", "deny", "depend", "describe",
    "deserve", "destroy", "determine", "develop", "differ", "disagree",
    "disappear", "discover", "discuss", "dislike", "distribute", "doubt",
    "drag", "dream", "dress", "drop", "drown", "dry", "earn", "educate",
    "encourage", "enjoy", "enter", "escape", "examine", "excite", "excuse",
    "exercise", "exist", "expand", "expect", "explain", "explode", "explore",
    "express", "extend", "face", "fail", "fear", "fight", "fill", "film",
    "fit", "fix", "flash", "float", "flow", "fly", "fold", "follow", "force",
    "forget", "forgive", "form", "found", "gain", "gather", "get", "give",
    "grab", "graduate", "grant", "greet", "grow", "guarantee", "guard",
    "guess", "guide", "handle", "hang", "happen", "harm", "hate", "head",
    "heal", "hear", "heat", "help", "hide", "hit", "hold", "hope", "hug",
    "hunt", "hurt", "identify", "ignore", "illustrate", "imagine", "imply",
    "impress", "improve", "include", "increase", "indicate", "influence",
    "inform", "insist", "install", "intend", "introduce", "invite", "involve",
    "iron", "judge", "kick", "kill", "kiss", "knock", "know", "lack", "land",
    "last", "laugh", "lay", "lead", "leak", "lean", "learn", "leave", "lend",
    "let", "lie", "lift", "light", "like", "limit", "link", "list", "listen",
    "live", "load", "lock", "look", "lose", "love", "lower", "maintain",
    "make", "manage", "matter", "mean", "measure", "meet", "melt", "mention",
    "mind", "miss", "mix", "mount", "move", "multiply", "murder", "name",
    "need", "nod", "note", "notice", "obtain", "occur", "offer", "open",
    "order", "own", "paint", "park", "part", "pass", "pay", "perform",
    "permit", "pick", "picture", "place", "plan", "plant", "play", "please",
    "point", "polish", "pour", "practise", "praise", "pray", "prefer",
    "prepare", "present", "press", "pretend", "prevent", "produce",
    "promise", "propose", "protect", "prove", "provide", "publish", "pull",
    "punch", "punish", "push", "put", "qualify", "question", "quit", "race",
    "rain", "raise", "reach", "read", "realize", "receive", "recognize",
    "recommend", "record", "reduce", "reflect", "refuse", "regard",
    "regret", "relate", "relax", "release", "remain", "remember", "remind",
    "remove", "repair", "repeat", "replace", "reply", "report", "represent",
    "require", "research", "respect", "rest", "result", "retire", "return",
    "reveal", "review", "ride", "ring", "rise", "risk", "roast", "rob",
    "roll", "rub", "ruin", "rule", "run", "rush", "sail", "satisfy", "save",
    "say", "scare", "scatter", "scold", "scream", "search", "seat", "see",
    "seek", "seem", "sell", "send", "sense", "separate", "serve", "set",
    "settle", "shake", "shall", "shape", "share", "shave", "shine", "ship",
    "shock", "shout", "show", "shut", "sing", "sink", "sit", "ski", "skip",
    "slap", "sleep", "slide", "slip", "smash", "smell", "smile", "smoke",
    "snap", "snatch", "sneeze", "solve", "sort", "sound", "spare", "speak",
    "speed", "spell", "spend", "spill", "spin", "spit", "split", "spoil",
    "spot", "spread", "spring", "squeeze", "stand", "stare", "start",
    "state", "stay", "steal", "stick", "sting", "stir", "stop", "store",
    "storm", "study", "stuff", "succeed", "suffer", "suggest", "suit",
    "supply", "support", "suppose", "surprise", "surround", "suspect",
    "swallow", "swear", "sweat", "sweep", "swell", "swim", "swing", "switch",
    "take", "talk", "taste", "teach", "tear", "tell", "tend", "test",
    "thank", "think", "threaten", "throw", "tie", "tighten", "touch",
    "tour", "tow", "trace", "trade", "train", "transfer", "translate",
    "transport", "trap", "travel", "treat", "trick", "trip", "trouble",
    "trust", "try", "turn", "twist", "type", "understand", "undertake",
    "unite", "update", "upgrade", "upset", "use", "value", "vanish",
    "vary", "vote", "wait", "wake", "walk", "wander", "want", "warn",
    "wash", "waste", "watch", "water", "wave", "wear", "weigh", "welcome",
    "whisper", "win", "wind", "wipe", "wish", "withdraw", "wonder", "work",
    "worry", "wrap", "write", "yawn", "yell", "yield",
    # past / participle forms that stem check might miss
    "was", "were", "been", "had", "did", "said", "got", "made", "went", "knew",
    "took", "saw", "came", "thought", "looked", "wanted", "gave", "used",
    "found", "told", "asked", "felt", "tried", "left", "called", "kept",
    "let", "began", "helped", "showed", "heard", "played", "ran", "moved",
    "lived", "believed", "brought", "stood", "lost", "paid", "met", "continued",
    "set", "learned", "learnt", "changed", "led", "understood", "watched",
    "followed", "stopped", "created", "spoke", "read", "allowed", "added",
    "spent", "grew", "opened", "walked", "won", "offered", "remembered",
    "loved", "considered", "appeared", "bought", "waited", "served", "died",
    "sent", "expected", "built", "stayed", "fell", "cut", "reached", "killed",
    "remained", "suggested", "raised", "passed", "sold", "required", "reported",
    "decided", "pulled", "returned", "explained", "carried", "developed",
    "hoped", "drove", "broke", "received", "agreed", "supported", "removed",
    "described", "lay", "discovered", "contained", "established", "housed",
    "closed", "ended", "constructed", "assigned", "existed", "finished",
    "wrote", "ate", "sat", "put", "became", "written", "eaten", "given",
    "taken", "seen", "gone", "known", "done", "spoken", "chosen", "frozen",
    "risen", "shaken", "fallen", "hidden", "shown", "grown", "thrown",
    "drawn", "blown", "driven", "ridden",
}
_NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
    "eighty", "ninety", "hundred", "thousand", "million", "billion",
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
    "eighth", "ninth", "tenth",
}
_COMMON_NOUN_SUFFIXES = (
    "tion", "sion", "ness", "ment", "ity", "ty", "er", "or", "ist", "ism",
    "age", "ure", "dom", "ship", "hood", "ence", "ance", "cy", "ics",
)
_COMMON_VERB_SUFFIXES = ("ing", "ify", "ize", "ise")
_COMMON_ADJ_SUFFIXES = ("ful", "less", "ous", "ive", "able", "ible", "al", "ic")


def _tag_english_token(word: str) -> str:
    """Simple POS tag for an English token."""
    lower = word.lower().strip("'")
    if not lower:
        return "PUNCT"
    if lower in _PRONOUNS:
        return "PRON"
    if lower in _ARTICLES:
        return "DET"
    if lower in _PREPOSITIONS:
        return "ADP"
    if lower in _AUXILIARIES:
        return "AUX"
    if lower in _CONJUNCTIONS:
        return "CONJ"
    if lower in _NEGATION_ADVERBS:
        return "ADV"
    if lower in _COMMON_ADVERBS:
        return "ADV"
    if lower in _COMMON_VERBS:
        return "VERB"
    if re.match(r"^\d+([.,]\d+)?s?$", lower):
        return "NUM"
    if lower in _NUMBER_WORDS:
        return "NUM"
    if lower in _ED_ADJECTIVES:
        return "ADJ"
    if lower in _SHORT_ADJECTIVES:
        return "ADJ"
    if lower in _IC_NOUNS:
        return "NOUN"

    # Generate possible base forms for stemming checks
    candidates = [lower]
    if lower.endswith("ing"):
        candidates.append(lower[:-3])
    if lower.endswith("ed"):
        candidates.append(lower[:-2])
    if lower.endswith("ies"):
        candidates.append(lower[:-3] + "y")
    if lower.endswith("es"):
        candidates.append(lower[:-2])
        candidates.append(lower[:-1])
    if lower.endswith("s") and not lower.endswith(("ss", "us", "is", "es")):
        candidates.append(lower[:-1])
    for base in candidates:
        if base in _COMMON_VERBS:
            return "VERB"

    if lower.endswith("ly") and len(lower) > 3:
        return "ADV"
    if any(lower.endswith(s) for s in _COMMON_VERB_SUFFIXES):
        return "VERB"
    if any(lower.endswith(s) for s in _COMMON_ADJ_SUFFIXES):
        return "ADJ"
    if any(lower.endswith(s) for s in _COMMON_NOUN_SUFFIXES):
        return "NOUN"
    if len(lower) <= 3:
        short_verbs = {"go", "do", "make", "take", "come", "see", "get", "know",
                       "think", "say", "use", "work", "feel", "seem", "look",
                       "become", "remain", "appear", "run", "eat", "sit", "put"}
        return "VERB" if lower in short_verbs else "NOUN"
    return "NOUN"


def _merge_proper_nouns(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Merge consecutive capitalized words into a single proper noun token."""
    result: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        word, pos = tokens[i]
        if pos == "SPACE" or not word or not word[0].isupper():
            result.append((word, pos))
            i += 1
            continue
        # Start of a possible proper noun phrase
        merged_words: list[str] = []
        j = i
        while j < len(tokens):
            w, p = tokens[j]
            if p == "SPACE":
                merged_words.append(w)
                j += 1
                continue
            if w and w[0].isupper() and p in ("NOUN", "PRON", "PROPN"):
                merged_words.append(w)
                j += 1
                continue
            break
        content = [w.strip() for w in merged_words if w.strip()]
        if len(content) > 1:
            display = " ".join(content)
            result.append((display, "PROPN"))
            i = j
        else:
            result.append((word, pos))
            i += 1
    return result


def _merge_infinitive_phrases(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Merge sentence-initial infinitive phrases like 'To learn English' into one noun token."""
    if not tokens:
        return tokens
    # Requires sentence to start with "To" + space + verb
    if tokens[0][0].lower() != "to" or tokens[0][1] != "ADP":
        return tokens
    if len(tokens) < 3 or tokens[1][1] != "SPACE" or tokens[2][1] != "VERB":
        return tokens
    # Must contain a linking/copular verb later to be a subject infinitive
    linking = {"is", "am", "are", "was", "were", "be", "been", "being", "seem", "seems", "seemed"}
    has_linking_later = any(
        j > 2 and tokens[j][1] in ("AUX", "VERB") and tokens[j][0].lower() in linking
        for j in range(len(tokens))
    )
    if not has_linking_later:
        return tokens

    merged: list[str] = [tokens[0][0], tokens[1][0], tokens[2][0]]
    j = 3
    # Absorb following objects/adjuncts of the infinitive verb (nouns/pronouns/adjectives/adverbs)
    # until we hit a linking verb or the main clause boundary.
    while j < len(tokens):
        w, p = tokens[j]
        if p == "SPACE":
            merged.append(w)
            j += 1
            continue
        if p in ("NOUN", "PRON", "PROPN", "ADJ", "ADV", "DET", "NUM"):
            merged.append(w)
            j += 1
            continue
        break
    content = [w.strip() for w in merged if w.strip()]
    if len(content) >= 2:
        display = " ".join(content)
        result = [(display, "NOUN")]
        result.extend(tokens[j:])
        return result
    return tokens


def _tokenize_english(text: str) -> list[tuple[str, str]]:
    """Tokenize English text into (word, pos) pairs preserving punctuation."""
    parts = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[^A-Za-z0-9\s]|[\s]+", text)
    tokens: list[tuple[str, str]] = []
    for part in parts:
        if part.isspace():
            tokens.append((part, "SPACE"))
        elif re.match(r"[A-Za-z0-9]", part):
            tokens.append((part, _tag_english_token(part)))
        else:
            tokens.append((part, "PUNCT"))
    tokens = _disambiguate_english_tags(tokens)
    tokens = _merge_proper_nouns(tokens)
    return _merge_infinitive_phrases(tokens)


def _disambiguate_english_tags(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Apply context rules to clean up ambiguous POS tags."""
    result = list(tokens)

    def _prev_content(i: int) -> tuple[str, str] | None:
        for j in range(i - 1, -1, -1):
            if result[j][1] != "SPACE":
                return result[j]
        return None

    def _next_content(i: int) -> tuple[str, str] | None:
        for j in range(i + 1, len(result)):
            if result[j][1] != "SPACE":
                return result[j]
        return None

    # -ing words preceded by determiners/articles/adjectives/quantifiers are likely nouns
    for i in range(len(result)):
        word, pos = result[i]
        if pos == "VERB" and word.lower().endswith("ing"):
            prev = _prev_content(i)
            if prev and prev[1] in ("DET", "ADJ", "NUM", "PRON"):
                result[i] = (word, "NOUN")

    # VERB-like words that sit inside a noun phrase (preceded by DET/ADJ/NUM/possessive)
    # are likely nouns: e.g. "his work", "the visit", "a red apple" (red is adj here).
    for i in range(len(result)):
        word, pos = result[i]
        if pos == "VERB":
            prev = _prev_content(i)
            if prev and prev[1] in ("DET", "ADJ", "NUM"):
                result[i] = (word, "NOUN")
            elif prev and prev[1] == "PRON" and prev[0].lower() in _POSSESSIVE_PRONOUNS:
                result[i] = (word, "NOUN")

    # AUX + VERB sequences: mark auxiliaries explicitly
    for i in range(len(result) - 1):
        word, pos = result[i]
        next_word, next_pos = result[i + 1]
        if pos in ("VERB", "AUX") and next_pos in ("VERB", "AUX"):
            if word.lower() in _AUXILIARIES:
                result[i] = (word, "AUX")
            if next_word.lower() in _AUXILIARIES:
                result[i + 1] = (next_word, "AUX")

    # Words between AUX and main verb that look like verbs are likely main verbs,
    # but known auxiliaries should stay AUX (e.g. passive "was constructed").
    for i in range(len(result)):
        word, pos = result[i]
        if pos == "AUX":
            for j in range(i + 1, len(result)):
                if result[j][1] in ("VERB", "AUX"):
                    if result[j][0].lower() not in _AUXILIARIES:
                        result[j] = (result[j][0], "VERB")
                    break

    # Modal + verb: ensure the verb after modal is VERB
    for i in range(len(result) - 1):
        word, pos = result[i]
        if pos == "AUX" and word.lower() in _MODALS:
            nxt = _next_content(i)
            if nxt and nxt[1] in ("NOUN", "ADP"):
                # Find the next token after modal to mark as verb if it looks verb-ish
                for j in range(i + 1, len(result)):
                    if result[j][1] == "SPACE":
                        continue
                    if result[j][1] in ("NOUN", "ADP"):
                        # Only convert if the word could reasonably be a verb
                        stem = result[j][0].lower()
                        if stem in _COMMON_VERBS or stem.endswith(("ing", "ed", "en")):
                            result[j] = (result[j][0], "VERB")
                    break

    # Relative pronouns and wh-words that introduce clauses and are followed by
    # a verb/auxiliary should be treated as pronouns (subjects/objects).
    wh_words = {"which", "who", "whom", "whose", "what"}
    for i in range(len(result)):
        word, pos = result[i]
        if pos == "CONJ" and word.lower() in wh_words:
            nxt = _next_content(i)
            if nxt and nxt[1] in ("VERB", "AUX"):
                result[i] = (word, "PRON")

    # Cleft complementizer "that": if "that" follows a verb/aux and is followed
    # by a subject + verb pattern, treat it as a conjunction rather than pronoun.
    for i in range(len(result)):
        word, pos = result[i]
        if word.lower() == "that" and pos == "PRON":
            prev = _prev_content(i)
            if prev and prev[1] in ("AUX", "VERB"):
                result[i] = (word, "CONJ")

    # Past participles after be-verbs/auxiliaries should be verbs (passive voice),
    # even if the -ed form is also a common adjective.
    be_verbs = {"am", "is", "are", "was", "were", "be", "been", "being"}
    for i in range(1, len(result)):
        word, pos = result[i]
        if pos == "ADJ" and (word.lower().endswith("ed") or word.lower().endswith("en")):
            prev = _prev_content(i)
            if prev and prev[0].lower() in be_verbs and prev[1] in ("AUX", "VERB"):
                result[i] = (word, "VERB")

    # Sentence-initial gerund/infinitive as subject: "Running is good exercise",
    # "To learn English is important". Convert the verb to NOUN so the linking
    # verb becomes the main predicate.
    # Pattern 1: VERB-ing + AUX/linking verb
    if result and result[0][1] == "VERB" and result[0][0].lower().endswith("ing"):
        nxt = _next_content(0)
        if nxt and nxt[1] in ("AUX", "VERB") and nxt[0].lower() in _LINKING_VERBS:
            result[0] = (result[0][0], "NOUN")
    # Pattern 2: "To" + VERB + AUX/linking verb
    if (
        len(result) >= 3
        and result[0][0].lower() == "to"
        and result[0][1] == "ADP"
        and result[1][1] == "SPACE"
        and result[2][1] == "VERB"
    ):
        nxt = _next_content(2)
        if nxt and nxt[1] in ("AUX", "VERB") and nxt[0].lower() in _LINKING_VERBS:
            result[2] = (result[2][0], "NOUN")

    return result


def _is_noun_like(tokens: list[tuple[str, str]], idx: int) -> bool:
    """Heuristic: is the token at idx likely a noun in context?"""
    word, pos = tokens[idx]
    if pos != "VERB":
        return pos in ("NOUN", "PRON")
    # VERB-like word preceded by determiner/adjective/possessive -> noun
    prev = None
    for j in range(idx - 1, -1, -1):
        if tokens[j][1] != "SPACE":
            prev = tokens[j]
            break
    if prev and prev[1] in ("DET", "ADJ", "NUM"):
        return True
    if prev and prev[1] == "PRON" and prev[0].lower() in _POSSESSIVE_PRONOUNS:
        return True
    return False


def _looks_like_participle(tokens: list[tuple[str, str]], idx: int) -> bool:
    """Heuristic: is the token at idx a likely past participle in passive voice?"""
    word, pos = tokens[idx]
    if pos != "VERB" and pos != "ADJ":
        return False
    lower = word.lower()
    if not (lower.endswith("ed") or lower.endswith("en") or lower in _IRREGULAR_PAST_PARTICIPLES):
        return False
    # Must follow a be-verb (possibly with intervening adverbs)
    be_verbs = {"am", "is", "are", "was", "were", "be", "been", "being"}
    i = idx - 1
    while i >= 0 and tokens[i][1] in ("SPACE", "ADV"):
        i -= 1
    return i >= 0 and tokens[i][0].lower() in be_verbs and tokens[i][1] in ("AUX", "VERB")


def _is_relative_clause_verb(tokens: list[tuple[str, str]], verb_idx: int) -> bool:
    """Heuristic: is verb_idx the verb inside a relative clause?

    Pattern: NOUN/PROPN + who/which/that (+ optional subject/adverb) + verb
    """
    rel_pronouns = {"who", "which", "that"}
    for r in range(verb_idx - 1, -1, -1):
        if tokens[r][1] == "SPACE":
            continue
        if tokens[r][0].lower() in rel_pronouns:
            j = r - 1
            while j >= 0 and tokens[j][1] == "SPACE":
                j -= 1
            return j >= 0 and tokens[j][1] in ("NOUN", "PROPN")
        # Stop searching if we cross another main verb before finding a rel pronoun.
        if tokens[r][1] in ("VERB", "AUX"):
            break
    return False


def _find_main_verb(tokens: list[tuple[str, str]]) -> int:
    """Find the main verb: prefer the last verb that is not noun-like.
    If a be-verb is followed by a clear past participle, prefer the participle
    (passive voice). If a verb is inside a relative clause and a later verb
    exists, prefer the later main-clause verb. If no candidate, fall back to a
    linking/copular verb.
    """
    candidates: list[int] = []
    for i, (word, pos) in enumerate(tokens):
        if pos == "VERB" and word.lower() not in _AUXILIARIES:
            candidates.append(i)
        elif pos == "AUX":
            candidates.append(i)

    # Passive voice: be-verb + past participle. Prefer the participle.
    for idx in reversed(candidates):
        if _looks_like_participle(tokens, idx):
            return idx

    # Relative clause: prefer the main-clause verb over the relative-clause verb.
    main_clause_verbs = [idx for idx in candidates if not _is_relative_clause_verb(tokens, idx)]
    if main_clause_verbs:
        candidates = main_clause_verbs

    if not candidates:
        # Try linking/copular verbs as a last resort
        for i, (word, pos) in enumerate(tokens):
            if pos in ("AUX", "VERB") and word.lower() in _LINKING_VERBS:
                return i
        return -1

    # Prefer VERB over AUX (e.g. "He is running" -> running)
    verb_only = [idx for idx in candidates if tokens[idx][1] == "VERB"]
    if verb_only:
        candidates = verb_only

    # Prefer last candidate that is not noun-like
    for idx in reversed(candidates):
        if not _is_noun_like(tokens, idx):
            return idx
    return candidates[0]


def _find_noun_phrases(tokens: list[tuple[str, str]]) -> list[tuple[int, int]]:
    """Find all noun phrase ranges [start, end) in tokens."""
    nps: list[tuple[int, int]] = []
    i = 0
    while i < len(tokens):
        pos = tokens[i][1]
        if pos == "SPACE":
            i += 1
            continue
        if pos in ("DET", "ADJ", "NUM", "PRON", "NOUN", "PROPN"):
            start = i
            while i < len(tokens) and tokens[i][1] in ("DET", "ADJ", "NUM", "PRON", "NOUN", "PROPN", "SPACE"):
                i += 1
            nps.append((start, i))
        else:
            i += 1
    return nps


def _np_head(tokens: list[tuple[str, str]], start: int, end: int) -> int:
    """Return index of the head noun/pronoun in a noun phrase."""
    head = end - 1
    while head >= start and tokens[head][1] not in ("NOUN", "PRON", "PROPN"):
        head -= 1
    return head


def _expand_coordinate_subject(
    tokens: list[tuple[str, str]],
    nps: list[tuple[int, int]],
    subject_idx: int,
) -> list[int]:
    """Expand subject to cover coordinated NPs such as 'Danny and Brandon'.

    Walks left from the NP containing subject_idx across 'and'/'or'
    conjunctions (and preceding commas in lists like 'A, B and C')
    and collects the head of each preceding NP.
    """
    extra: list[int] = []
    current_np: tuple[int, int] | None = None
    for np in nps:
        if np[0] <= subject_idx < np[1]:
            current_np = np
            break
    if not current_np:
        return extra

    saw_conjunction = False
    pos = current_np[0] - 1
    while pos >= 0:
        while pos >= 0 and tokens[pos][1] == "SPACE":
            pos -= 1
        if pos < 0:
            break
        word, word_pos = tokens[pos]
        if word_pos == "CONJ" and word.lower() in ("and", "or"):
            saw_conjunction = True
        elif saw_conjunction and word == ",":
            pass  # comma in a conjunction list (A, B and C)
        else:
            break

        found = False
        for np in reversed(nps):
            if np[1] <= pos:
                head = _np_head(tokens, np[0], np[1])
                if head >= np[0]:
                    extra.append(head)
                current_np = np
                pos = np[0] - 1
                found = True
                break
        if not found:
            break
    return extra


def _next_content_pos(tokens: list[tuple[str, str]], idx: int) -> str | None:
    """Return the POS of the next non-space token after idx, or None."""
    for j in range(idx + 1, len(tokens)):
        if tokens[j][1] != "SPACE":
            return tokens[j][1]
    return None


_TIME_NOUNS = {
    "today", "tomorrow", "yesterday", "tonight", "morning", "afternoon", "evening",
    "night", "day", "week", "month", "year", "summer", "winter", "spring", "autumn",
    "fall", "season", "century", "decade", "moment", "minute", "hour", "second",
    "time", "date", "weekend", "weekday",
}
_TIME_DETERMINERS = {"next", "last", "this", "every", "each", "all", "the", "a", "an"}


def _is_time_np(tokens: list[tuple[str, str]], start: int, end: int) -> bool:
    """Heuristic: does the NP look like a time adverbial?"""
    has_time_noun = False
    has_time_det = False
    for k in range(start, end):
        word_lower = tokens[k][0].lower()
        if word_lower in _TIME_NOUNS:
            has_time_noun = True
        if word_lower in _TIME_DETERMINERS:
            has_time_det = True
    # "next summer", "last year", "this morning", "every day"
    if has_time_noun and has_time_det:
        return True
    # bare time nouns at the end are often adverbial too
    if has_time_noun and end >= len(tokens):
        return True
    return False


def _is_time_token(tokens: list[tuple[str, str]], idx: int) -> bool:
    """Heuristic: is this token part of a time expression?"""
    word_lower = tokens[idx][0].lower()
    if word_lower in _TIME_NOUNS:
        return True
    if word_lower in _TIME_DETERMINERS:
        # "next"/"last" alone only counts as time if followed by a time noun
        for j in range(idx + 1, len(tokens)):
            if tokens[j][1] == "SPACE":
                continue
            return tokens[j][0].lower() in _TIME_NOUNS
    return False


def _find_passive_aux(tokens: list[tuple[str, str]], verb_idx: int) -> int:
    """If the main verb is part of a passive construction, return the be-verb index."""
    word, pos = tokens[verb_idx]
    lower = word.lower()
    # Progressive -ing is not passive; only past participles form the passive.
    is_participle = (
        lower.endswith("ed")
        or lower.endswith("en")
        or pos == "ADJ"
        or lower in _IRREGULAR_PAST_PARTICIPLES
    )
    if not is_participle:
        return -1
    be_verbs = {"am", "is", "are", "was", "were", "be", "been", "being"}
    i = verb_idx - 1
    while i >= 0 and tokens[i][1] in ("SPACE", "ADV"):
        i -= 1
    if i >= 0 and tokens[i][0].lower() in be_verbs and tokens[i][1] in ("AUX", "VERB"):
        return i
    return -1


def _find_cleft_subject(tokens: list[tuple[str, str]]) -> tuple[int, int] | None:
    """Detect cleft sentence 'It is/was ... that ...'.

    Returns (it_index, that_index) if detected, otherwise None.
    """
    be_verbs = {"is", "am", "are", "was", "were", "be", "been", "being"}
    if not tokens:
        return None
    if tokens[0][0].lower() != "it" or tokens[0][1] not in ("PRON", "NOUN"):
        return None
    # Find the first content word after It
    first_aux = -1
    for j in range(1, len(tokens)):
        if tokens[j][1] == "SPACE":
            continue
        if tokens[j][0].lower() in be_verbs and tokens[j][1] in ("AUX", "VERB"):
            first_aux = j
        break
    if first_aux < 0:
        return None
    # Look for 'that' later in the sentence
    for j in range(first_aux + 1, len(tokens)):
        if tokens[j][1] == "SPACE":
            continue
        if tokens[j][0].lower() == "that":
            return (0, j)
        # Only keep scanning across a small window of content words; bail on
        # another finite verb to avoid false positives.
        if tokens[j][1] in ("VERB", "AUX") and j != first_aux:
            break
    return None


def analyze_english(text: str) -> list[dict[str, Any]]:
    """Analyze an English sentence using lightweight heuristics."""
    tokens = _tokenize_english(text)
    if not tokens:
        return []

    verb_idx = _find_main_verb(tokens)
    nps = _find_noun_phrases(tokens)

    subject_idx = -1
    extra_subject_indices: list[int] = []
    object_indices: list[int] = []
    cleft = _find_cleft_subject(tokens)

    if verb_idx >= 0:
        passive_aux = _find_passive_aux(tokens, verb_idx)
        passive = passive_aux >= 0
        subject_boundary = passive_aux if passive else verb_idx
        # In cleft sentences, the formal subject 'It' is before 'that'.
        if cleft:
            subject_idx = cleft[0]

        # Subject: the NP immediately before the verb/auxiliary whose head is a noun/pronoun
        for np in reversed(nps):
            if np[1] > subject_boundary:
                continue
            head = _np_head(tokens, np[0], np[1])
            if head >= np[0] and tokens[head][1] in ("NOUN", "PRON", "PROPN"):
                if subject_idx < 0:
                    subject_idx = head
                elif cleft and head != subject_idx:
                    extra_subject_indices.append(head)
                break

        # If the chosen subject is a relative pronoun, the real main-clause subject
        # is the antecedent noun before it.
        if subject_idx >= 0 and tokens[subject_idx][0].lower() in {"who", "which", "that"}:
            j = subject_idx - 1
            while j >= 0 and tokens[j][1] == "SPACE":
                j -= 1
            if j >= 0 and tokens[j][1] in ("NOUN", "PROPN"):
                subject_idx = j

        # In cleft sentences, also capture the real subject after 'that'.
        if cleft:
            that_idx = cleft[1]
            for np in nps:
                if np[0] <= that_idx:
                    continue
                head = _np_head(tokens, np[0], np[1])
                if head >= np[0] and tokens[head][1] in ("NOUN", "PRON", "PROPN"):
                    extra_subject_indices.append(head)
                    break

        # Coordinate subjects: "Danny and Brandon were cut..."
        if subject_idx >= 0:
            extra_subject_indices.extend(_expand_coordinate_subject(tokens, nps, subject_idx))

        if not passive:
            # Objects: nouns/pronouns after the main verb, skipping time adverbials
            # (e.g. "next summer") and possessive pronouns ("her homework").
            k = verb_idx + 1
            while k < len(tokens):
                word, pos = tokens[k]
                if pos == "SPACE":
                    k += 1
                    continue
                if pos in ("NOUN", "PROPN"):
                    if not _is_time_token(tokens, k):
                        object_indices.append(k)
                elif pos == "PRON":
                    if word.lower() not in _POSSESSIVE_PRONOUNS and not _is_time_token(tokens, k):
                        object_indices.append(k)
                k += 1

    # Build roles
    result: list[dict[str, Any]] = []
    for i, (word, pos) in enumerate(tokens):
        role = "无"
        if pos in ("SPACE", "PUNCT"):
            role = "无"
        elif i == subject_idx or i in extra_subject_indices:
            role = "主语"
        elif pos == "PRON" and (
            word.lower() in _POSSESSIVE_PRONOUNS
            or _next_content_pos(tokens, i) == "NOUN"
        ):
            role = "定语"
        elif i in object_indices:
            role = "宾语"
        elif i == verb_idx:
            role = "谓语"
        elif pos in ("ADJ", "DET", "NUM"):
            role = "定语"
        elif pos in ("ADV", "ADP"):
            role = "状语"
        elif pos == "PROPN":
            # Proper nouns behave like common nouns when not already assigned.
            role = "宾语"
        elif pos == "AUX":
            # Modal auxiliaries (can, may, will, etc.) before the main verb express
            # modality and are labeled as adverbial in this scheme.
            if word.lower() in _MODALS and i < verb_idx:
                role = "状语"
            else:
                role = "无"
        elif pos == "CONJ":
            role = "无"
        result.append({"word": word, "role": role})

    return result


# ---------------------------------------------------------------------------
# Chinese analyzer
# ---------------------------------------------------------------------------

_CH_COMMON_VERBS = {
    "给", "送", "拿", "写", "告诉", "教", "借", "还", "卖", "买", "换",
    "吃", "喝", "看", "听", "读", "说", "讲", "问", "答", "唱", "跳",
    "走", "跑", "坐", "站", "睡", "醒", "穿", "戴", "洗", "刷", "擦",
    "开", "关", "放", "收", "接", "打", "拉", "推", "踢", "拍",
    "爱", "喜欢", "恨", "怕", "想", "知道", "认识", "觉得", "认为", "记得",
    "有", "没有", "在", "是", "变成", "成为", "叫", "让", "使",
    "完成", "结束", "开始", "继续", "停止", "进行", "发生", "出现",
    "踢", "打", "唱", "睡", "起", "升", "下", "上", "进", "出", "回",
    "下雨", "刮风", "下雪",
    "来", "去", "到", "过", "错", "对", "住", "完", "好", "懂", "见",
    "哭", "笑", "找", "带", "发", "用", "做", "作", "买", "卖", "等",
    "问", "答", "活", "死", "醒", "累", "饿", "饱",
}

_CH_MODALS = {"要", "会", "能", "能够", "可以", "应该", "应当", "必须", "得", "敢", "肯", "愿", "愿意"}
_CH_ASPECT_MARKERS = {"正在", "在", "正", "了", "过", "着", "没", "没有"}
_CH_PARTICLES = {"的", "地", "得", "着", "了", "过", "吗", "呢", "吧", "啊", "呀", "哇", "嘛"}
_CH_CONJUNCTIONS = {"如果", "就", "虽然", "但是", "但", "因为", "所以", "因此", "不仅", "而且", "并且", "或", "或者", "和", "跟", "与", "同"}

_CH_MEASURE_WORDS = {
    "个", "本", "张", "只", "条", "件", "把", "杯", "瓶", "支", "双",
    "位", "种", "套", "份", "块", "片", "群", "棵", "朵", "粒", "颗",
    "根", "串", "包", "箱", "袋", "盒", "盘", "碗", "次", "遍", "顿",
    "声", "下", "回", "层", "面", "间", "座", "部", "首", "句", "段",
    "篇", "页", "章", "节",
}

_CH_RESULT_COMPLEMENTS = {
    "完", "好", "清楚", "懂", "见", "到", "开", "上", "下", "过", "错", "对",
    "累", "饿", "饱", "干净", "破", "坏", "死", "活", "醒", "睡", "走", "跑",
    "掉", "成", "住", "起", "出来", "出去", "过来", "过去", "下来", "上去",
    "起来", "下去",
}

_CH_DIRECTION_WORDS = {"上", "下", "里", "外", "中", "间", "旁", "边", "前", "后", "左", "右"}

# Time words that should NOT be split from following nouns (they are complete time words)
_CH_TIME_WORDS = {
    "今天", "明天", "昨天", "现在", "当时", "以前", "以后", "后来", "刚才", "最近",
    "平时", "将来", "过去", "未来", "目前", "当前", "早晨", "早上", "上午", "中午",
    "下午", "晚上", "夜间", "夜里", "白天", "周末", "今年", "明年", "去年", "本月",
    "上月", "下月", "本周", "上周", "下周", "春天", "夏天", "秋天", "冬天",
}

# Common adjectives jieba may mis-tag as nouns/places
_CH_COMMON_ADJECTIVES = {
    "美丽", "漂亮", "好看", "难看", "重要", "容易", "难", "困难", "简单", "复杂",
    "高兴", "快乐", "开心", "难过", "伤心", "生气", "害怕", "勇敢", "聪明", "笨",
    "大", "小", "多", "少", "长", "短", "高", "低", "快", "慢", "远", "近",
    "新", "旧", "老", "年轻", "好", "坏", "对", "错", "真", "假", "贵", "便宜",
    "干净", "脏", "整齐", "乱", "安静", "热闹", "危险", "安全", "健康", "舒服",
    "累", "饿", "饱", "渴", "困", "冷", "热", "暖和", "凉快",
}

# Common verb-object compounds that jieba may merge as nouns.
# Note: words that can also be subjects/objects (e.g. 跑步, 睡觉) are intentionally
# excluded here; they are handled by context rules instead.
_CH_VO_COMPOUNDS = {
    "踢足球": ("踢", "足球"),
    "打篮球": ("打", "篮球"),
    "弹钢琴": ("弹", "钢琴"),
    "拉小提琴": ("拉", "小提琴"),
    "唱歌": ("唱", "歌"),
    "跳舞": ("跳", "舞"),
    "吃饭": ("吃", "饭"),
    "喝水": ("喝", "水"),
    "看书": ("看", "书"),
    "写字": ("写", "字"),
    "读书": ("读", "书"),
    "说话": ("说", "话"),
    "走路": ("走", "路"),
    "回家": ("回", "家"),
    "出门": ("出", "门"),
    "上车": ("上", "车"),
    "下车": ("下", "车"),
    "上班": ("上", "班"),
    "下班": ("下", "班"),
    "上学": ("上", "学"),
    "放学": ("放", "学"),
    "开会": ("开", "会"),
    "关门": ("关", "门"),
    "开门": ("开", "门"),
    "打电话": ("打", "电话"),
    "买东西": ("买", "东西"),
    "做作业": ("做", "作业"),
    "洗衣服": ("洗", "衣服"),
    "看电视": ("看", "电视"),
    "看电影": ("看", "电影"),
    "听音乐": ("听", "音乐"),
    "玩游戏": ("玩", "游戏"),
    "刮风": ("刮", "风"),
    "下雪": ("下", "雪"),
}

# Special multi-character tokens that jieba may merge and need explicit splitting.
_CH_SPECIAL_SPLITS = {
    "待在家里": [("待", "v"), ("在", "p"), ("家里", "n")],
    "坐在椅子上": [("坐", "v"), ("在", "p"), ("椅子", "n"), ("上", "f")],
    "躺在床上": [("躺", "v"), ("在", "p"), ("床", "n"), ("上", "f")],
    "站在门口": [("站", "v"), ("在", "p"), ("门口", "n")],
    "走在路上": [("走", "v"), ("在", "p"), ("路", "n"), ("上", "f")],
    "放在桌上": [("放", "v"), ("在", "p"), ("桌", "n"), ("上", "f")],
    "写在黑板上": [("写", "v"), ("在", "p"), ("黑板", "n"), ("上", "f")],
    "太阳升": [("太阳", "n"), ("升", "v")],
    "太阳落": [("太阳", "n"), ("落", "v")],
    "小鸟唱": [("小鸟", "n"), ("唱", "v")],
    "小鸟飞": [("小鸟", "n"), ("飞", "v")],
    "关上": [("关", "v"), ("上", "f")],
    "打开": [("打", "v"), ("开", "v")],
    "关上": [("关", "v"), ("上", "f")],
    "坐下": [("坐", "v"), ("下", "f")],
    "放在": [("放", "v"), ("在", "p")],
    "走在": [("走", "v"), ("在", "p")],
    "坐在": [("坐", "v"), ("在", "p")],
    "站在": [("站", "v"), ("在", "p")],
    "躺在": [("躺", "v"), ("在", "p")],
    "起来": [("起", "v"), ("来", "f")],
    "上有": [("上", "f"), ("有", "v")],
    "下有": [("下", "f"), ("有", "v")],
    "里有": [("里", "f"), ("有", "v")],
    "里有": [("里", "f"), ("有", "v")],
    "外有": [("外", "f"), ("有", "v")],
}

# Words that should never be split
_CH_UNSPLITTABLE = {
    "桌子", "椅子", "房子", "杯子", "盘子", "瓶子", "本子", "筷子", "勺子",
    "帽子", "鞋子", "袜子", "裤子", "裙子", "衣服", "被子", "毯子", "垫子",
    "镜子", "框子", "盘子", "盆子", "罐子", "亭子", "牌子", "例子", "孙子",
    "儿子", "女儿", "老子", "孩子", "日子", "面子", "胆子", "性子", "片子",
    "个子", "条子", "本子", "票子", "石子", "棋子", "珠子", "银子", "金子",
    "完成", "成为", "变成", "认为", "觉得", "记得", "知道", "喜欢", "告诉",
    "下雨", "刮风", "下雪",
}


def _ch_is_nounish(flag: str, word: str) -> bool:
    """Whether jieba flag looks like a noun/pronoun or locative noun."""
    if flag.startswith(("n", "r")):
        return True
    # Verbal nouns (vn) and nominalized verbs can act as nouns
    if flag == "vn":
        return True
    if flag in ("i", "j", "l", "s"):
        return True
    return False


def _ch_is_verbish(flag: str, word: str) -> bool:
    """Whether jieba flag or word looks like a verb."""
    if word in _CH_COMMON_VERBS:
        return True
    if flag.startswith("v"):
        return True
    return False


def _ch_is_modal(word: str, flag: str) -> bool:
    return word in _CH_MODALS


def _split_chinese_tokens(words: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Post-process jieba tokens for finer granularity and corrected POS."""
    result: list[tuple[str, str]] = []
    i = 0
    while i < len(words):
        word, flag = words[i]

        # Never split known whole words
        if word in _CH_UNSPLITTABLE:
            result.append((word, "n"))
            i += 1
            continue

        # Explicit special splits for idioms / merged phrases
        if word in _CH_SPECIAL_SPLITS:
            result.extend(_CH_SPECIAL_SPLITS[word])
            i += 1
            continue

        # Split known verb-object compounds (jieba may tag as noun)
        if word in _CH_VO_COMPOUNDS:
            v, o = _CH_VO_COMPOUNDS[word]
            result.append((v, "v"))
            result.append((o, "n"))
            i += 1
            continue

        # Split number + measure + noun groups
        m = re.match(r"^([零一二三四五六七八九十百千万亿\d]+)([" + "".join(_CH_MEASURE_WORDS) + r"])(.+)$", word)
        if m:
            num, meas, rest = m.group(1), m.group(2), m.group(3)
            result.append((num, "m"))
            result.append((meas, "q"))
            result.append((rest, "n"))
            i += 1
            continue

        # Split measure + noun when jieba merges them wrongly: e.g. "本书", "个苹果"
        if len(word) >= 2:
            m = re.match(r"^(" + "|".join(re.escape(w) for w in sorted(_CH_MEASURE_WORDS, key=len, reverse=True)) + r")(.+)$", word)
            if m and m.group(2) and word not in _CH_UNSPLITTABLE:
                result.append((m.group(1), "q"))
                result.append((m.group(2), "n"))
                i += 1
                continue

        # Split pronoun + noun when jieba merges them wrongly: e.g. "他书", "那部"
        m = re.match(r"^([他她它你我这那])(.+)$", word)
        if m and m.group(2):
            tail = m.group(2)
            # Don't split plural pronouns like 他们/她们/它们/我们/你们/咱们
            if tail == "们":
                result.append((word, "r"))
                i += 1
                continue
            # If the second part is a measure word, keep it as measure
            tail_pos = "n"
            if tail in _CH_MEASURE_WORDS:
                tail_pos = "q"
            result.append((m.group(1), "r"))
            result.append((tail, tail_pos))
            i += 1
            continue

        # Split time word + noun when jieba merges them: e.g. "今天天气"
        m = re.match(r"^(今天|明天|昨天|现在|当时|以前|以后|后来|刚才|最近|平时|将来|过去)(.+)$", word)
        if m and m.group(2):
            result.append((m.group(1), "t"))
            result.append((m.group(2), "n"))
            i += 1
            continue

        # Split verb-complement compounds like 读完， 看完， 给了
        if _ch_is_verbish(flag, word) and len(word) >= 2:
            if word.endswith("了") and len(word) > 1:
                stem = word[:-1]
                if stem:
                    result.append((stem, "v"))
                    result.append(("了", "u"))
                    i += 1
                    continue
            if word.endswith("过") and len(word) > 1:
                stem = word[:-1]
                if stem:
                    result.append((stem, "v"))
                    result.append(("过", "u"))
                    i += 1
                    continue
            if word.endswith("着") and len(word) > 1:
                stem = word[:-1]
                if stem:
                    result.append((stem, "v"))
                    result.append(("着", "u"))
                    i += 1
                    continue
            for comp in sorted(_CH_RESULT_COMPLEMENTS, key=len, reverse=True):
                if word.endswith(comp) and len(word) > len(comp):
                    stem = word[:-len(comp)]
                    if stem:
                        result.append((stem, "v"))
                        result.append((comp, "v"))
                        break
            else:
                result.append((word, flag))
        else:
            result.append((word, flag))
        i += 1
    return result


def _ch_fix_pos(words: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Apply custom POS corrections after segmentation."""
    result: list[tuple[str, str]] = []
    for word, flag in words:
        # Keep jieba localizer tags first.
        if flag == "f":
            result.append((word, "f"))
            continue
        # Force common verbs to verb tag
        if word in _CH_COMMON_VERBS:
            result.append((word, "v"))
            continue
        # Force common adjectives to adjective tag
        if word in _CH_COMMON_ADJECTIVES:
            result.append((word, "a"))
            continue
        # Time words
        if word in _CH_TIME_WORDS:
            result.append((word, "t"))
            continue
        # Direction/localizers that jieba did not already tag as f
        if word in _CH_DIRECTION_WORDS:
            result.append((word, "f"))
            continue
        # 请 is an adverbial polite marker in requests
        if word == "请":
            result.append((word, "d"))
            continue
        # 年/月/日 as time words
        if word in {"年", "月", "日", "天", "号", "点", "分", "秒", "刻", "周", "礼拜"}:
            result.append((word, "t"))
            continue
        result.append((word, flag))
    return result


def analyze_chinese(text: str) -> list[dict[str, Any]]:
    """Analyze a Chinese sentence using jieba + heuristic rules."""
    if not text:
        return []

    raw = list(pseg.cut(text))
    words = _ch_fix_pos(_split_chinese_tokens(raw))

    # Find main verb: first strong verb (not just 是/在/有 if possible).
    # Skip modal verbs when they are immediately followed by another verb.
    verb_idx = -1
    for i, (word, flag) in enumerate(words):
        if _ch_is_verbish(flag, word) and word not in {"是", "有", "在"}:
            if _ch_is_modal(word, flag) and i + 1 < len(words) and _ch_is_verbish(words[i + 1][1], words[i + 1][0]):
                continue
            verb_idx = i
            break
    if verb_idx == -1:
        for i, (word, flag) in enumerate(words):
            if _ch_is_verbish(flag, word):
                if _ch_is_modal(word, flag) and i + 1 < len(words) and _ch_is_verbish(words[i + 1][1], words[i + 1][0]):
                    continue
                verb_idx = i
                break

    # If no real verb found, treat 是/有/在 as predicate if present
    if verb_idx == -1:
        for i, (word, flag) in enumerate(words):
            if word in {"是", "有", "在"}:
                verb_idx = i
                break

    # Prefer copula 是 when the current verb candidate is a verbal noun/adjective
    # and 是 sits between subject and complement: e.g. "跑步是很好的运动".
    if verb_idx >= 0:
        current_word, current_flag = words[verb_idx]
        if current_flag in ("vn", "a") or current_word in _CH_COMMON_ADJECTIVES:
            for i, (word, flag) in enumerate(words):
                if word == "是" and i < verb_idx:
                    # 是 must be followed by a noun/adjective/verbal noun
                    if i + 1 < len(words) and words[i + 1][1].startswith(("n", "a", "v")):
                        verb_idx = i
                        break

    # Existence sentence: location + direction + 有 + object, e.g. "桌子上有一本书".
    # The noun+direction form a location adverbial, and 有 is the predicate.
    location_adverbial_indices: list[int] = []
    for i, (word, flag) in enumerate(words):
        if (
            word in {"有", "没有"}
            and i > 0
            and words[i - 1][0] in _CH_DIRECTION_WORDS
            and i - 2 >= 0
            and _ch_is_nounish(words[i - 2][1], words[i - 2][0])
        ):
            verb_idx = i
            location_adverbial_indices = [i - 2, i - 1]
            break

    # Detect 把字句 / 被字句
    ba_idx = -1
    bei_idx = -1
    for i, (word, flag) in enumerate(words):
        if word == "把" and i < verb_idx:
            ba_idx = i
        elif word == "被" and i < verb_idx:
            bei_idx = i

    # Find subject: first noun/pronoun before verb, skipping attributives and time words
    subject_idx = -1
    if verb_idx > 0:
        limit = verb_idx
        if ba_idx >= 0:
            limit = ba_idx
        elif bei_idx >= 0:
            limit = bei_idx
        for i in range(limit):
            word, flag = words[i]
            if not _ch_is_nounish(flag, word):
                continue
            # Skip if this word is followed by 的 (it's an attributive modifier)
            if i + 1 < len(words) and words[i + 1][0] == "的":
                continue
            # Skip time words as subjects unless no other candidate
            if flag == "t":
                continue
            subject_idx = i
            break

    # In existence sentences the location phrase is the adverbial, not the subject.
    if location_adverbial_indices:
        subject_idx = -1

    # No verb found: try adjective predicate (topic-comment) e.g. "天气很好"
    adjective_predicate = False
    if verb_idx == -1:
        adj_indices = [i for i, (_, f) in enumerate(words) if f.startswith("a")]
        if adj_indices:
            last_adj = adj_indices[-1]
            # If there is a 的 anywhere, this is likely a noun phrase, not a predicate
            has_de = any(words[k][0] == "的" for k in range(len(words)))
            if not has_de:
                for i in range(last_adj - 1, -1, -1):
                    if _ch_is_nounish(words[i][1], words[i][0]):
                        subject_idx = i
                        verb_idx = last_adj
                        adjective_predicate = True
                        break

    # Find object(s)
    object_indices: list[int] = []
    bei_agent_indices: list[int] = []
    if verb_idx >= 0:
        if ba_idx >= 0 and ba_idx + 1 < verb_idx:
            head = ba_idx + 1
            while head < verb_idx and (words[head][1].startswith(("n", "r")) or words[head][0] in _CH_MEASURE_WORDS):
                if _ch_is_nounish(words[head][1], words[head][0]):
                    object_indices.append(head)
                head += 1
            if not object_indices:
                object_indices.append(ba_idx + 1)
        elif bei_idx >= 0:
            # 被字句: the patient/topic before 被 is the subject (受事主语).
            # The agent after 被 together with 被 forms an adverbial phrase.
            for i in range(bei_idx - 1, -1, -1):
                if _ch_is_nounish(words[i][1], words[i][0]):
                    subject_idx = i
                    break
            if subject_idx < 0 and bei_idx + 1 < verb_idx:
                # fallback: if no patient before 被, the agent becomes subject
                agent_idx = bei_idx + 1
                if _ch_is_nounish(words[agent_idx][1], words[agent_idx][0]):
                    subject_idx = agent_idx
            # Agent after 被 (until the verb) is part of the adverbial.
            agent = bei_idx + 1
            while agent < verb_idx and (words[agent][1].startswith(("n", "r")) or words[agent][0] in _CH_MEASURE_WORDS):
                if _ch_is_nounish(words[agent][1], words[agent][0]):
                    bei_agent_indices.append(agent)
                agent += 1
        else:
            # Normal SVO: find nouns/pronouns after verb,
            # but skip location phrases like "在家里" / "在桌上".
            for i in range(verb_idx + 1, len(words)):
                word, flag = words[i]
                if not _ch_is_nounish(flag, word):
                    continue
                # Skip noun immediately after 在 (location)
                if i > 0 and words[i - 1][0] == "在":
                    continue
                object_indices.append(i)

    # Embedded verb-object as object of main verb, e.g. "喜欢吃苹果"
    for obj_i in list(object_indices):
        prev = obj_i - 1
        if prev > verb_idx and _ch_is_verbish(words[prev][1], words[prev][0]):
            object_indices.append(prev)

    # Build roles
    result: list[dict[str, Any]] = []
    for i, (word, flag) in enumerate(words):
        role = "无"
        if i == subject_idx:
            role = "主语"
        elif i in location_adverbial_indices:
            role = "状语"
        # Attributive modifier followed by 的 (e.g. 我的书)
        elif i + 1 < len(words) and words[i + 1][0] == "的":
            role = "定语"
        # Demonstrative pronoun before measure/noun, e.g. "这本书"
        elif word in ("这", "那", "此") and i + 1 < len(words) and (words[i + 1][1].startswith(("n", "q", "m")) or words[i + 1][0] in _CH_MEASURE_WORDS):
            role = "定语"
        elif i in object_indices:
            role = "宾语"
        elif i == verb_idx:
            role = "谓语"
        elif i in bei_agent_indices:
            role = "状语"
        elif word == "把" or word == "被":
            role = "状语"
        # Noun/pronoun that is the object of a preposition (e.g. 在家里)
        # forms a prepositional phrase functioning as an adverbial.
        elif (
            i > 0
            and words[i - 1][0] in {"在", "从", "向", "到", "用", "给", "对", "对于", "往", "朝", "比"}
            and _ch_is_nounish(flag, word)
        ):
            role = "状语"
        # Complement after 得, e.g. "跑得很快"
        elif i > 0 and words[i - 1][0] == "得":
            role = "补语"
        # Number immediately before a time word is part of time adverbial
        elif flag.startswith("m") and i + 1 < len(words) and words[i + 1][0] in {"年", "月", "日", "天", "号", "点", "分", "秒", "刻", "周", "礼拜"}:
            role = "状语"
        # Modal verbs before main verb -> 状语
        elif _ch_is_modal(word, flag) and i < verb_idx:
            role = "状语"
        # Aspect markers
        elif word in {"正在", "正", "在"}:
            role = "状语"
        elif flag == "t":
            role = "状语"
        elif flag == "f":
            role = "状语"
        elif flag == "s":
            role = "状语"
        elif word in _CH_PARTICLES:
            role = "无"
        elif _ch_is_verbish(flag, word):
            if i > verb_idx:
                role = "补语"
            else:
                role = "状语"
        elif flag.startswith("a") or flag.startswith("b"):
            role = "定语"
        elif flag.startswith("d"):
            role = "状语"
        elif flag.startswith("m") or flag.startswith("q"):
            role = "定语"
        elif flag.startswith("p"):
            role = "状语"
        elif flag.startswith("c"):
            role = "无"
        elif flag.startswith("w"):
            role = "无"
        elif flag.startswith("y"):
            role = "无"
        elif flag.startswith("z"):
            role = "状语"
        result.append({"word": word, "role": role})

    return result


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences/clauses for per-clause analysis."""
    # Split on sentence-ending punctuation and Chinese comma/semicolon.
    # For English commas, only split when the following token looks like the
    # start of a subordinate/relative clause (which/who/that/when/because...),
    # so that lists like "Alice, Bob and Charlie" stay together.
    clause_starters = "which|who|whom|whose|that|when|where|why|because|since|although|though|while|if|unless|whether|after|before"
    sentences = re.split(
        r"(?<=[.!?。！？…；;])(?:\s+|(?=\S)|$)|"
        r"(?<=，)(?:\s+|(?=\S)|$)|"
        r"(?<=,)(?=\s*(?:" + clause_starters + r")\b)(?:\s+|(?=\S)|$)",
        text,
    )
    return [s.strip() for s in sentences if s.strip()]


def _is_chinese(text: str) -> bool:
    """Return True if text contains Chinese characters.
    Short clauses like '2020年，' can fall below a ratio threshold, so any
    Chinese character is enough to dispatch to the Chinese analyzer.
    """
    if not text:
        return False
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def analyze(text: str) -> list[dict[str, Any]]:
    """Dispatch to language-specific local analyzer, sentence by sentence."""
    if not text or not text.strip():
        return []
    text = text.strip()
    logger.info("Local analysis start: text_len=%d", len(text))

    sentences = _split_sentences(text)
    result: list[dict[str, Any]] = []
    for sent in sentences:
        if _is_chinese(sent):
            result.extend(analyze_chinese(sent))
        else:
            result.extend(analyze_english(sent))

    logger.info("Local analysis done: tokens=%d", len(result))
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tests = [
        "他读完了三本书。",
        "He reads three books.",
        "The building now houses the Sherlock Holmes Museum.",
        "I gave him a book yesterday.",
        "我昨天给了他一本书。",
        "美丽的花朵在风中轻轻摇摆。",
        "She quickly finished her homework.",
        "我把书看完了。",
        "It was not until the 1930s that the building was constructed.",
        "这本书被我看完了。",
        "今天天气很好。",
        "小明喜欢吃苹果。",
    ]
    for t in tests:
        print(f"\n{t}")
        for r in analyze(t):
            if r["role"] != "无":
                print(f"  {r['word']}: {r['role']}")
