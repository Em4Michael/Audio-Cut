#!/usr/bin/env python3
"""
Tab Audio Recorder — Transcription Server (Ermis V2 Compliant)
Uses OpenAI Whisper API (cloud) + FastAPI.
Applies full Ermis V2 transcription rules as post-processing.

Key improvements:
  - Aggressive Whisper prompt to preserve fillers, hesitations, non-standard grammar
  - Comprehensive backchannel normalization (Module 2)
  - Full tag handling (Module 3): [fp], [hn], [laughter], [bg], [artifact], (())
  - Informal contraction preservation (gonna, wanna, gotta, lemme, gimme, etc.)
  - Extended word normalization (haaaate → hate)
  - Proper "ok" normalization (okay/O.K. → ok)
  - Number → spoken word expansion
  - Symbol → word expansion ($, %, &, €, £)
  - Punctuation stripping (keep apostrophes, hyphens only)
  - temperature=0.0 for more literal Whisper output

FUNDAMENTAL LIMITATION:
  Whisper normalizes speech — it corrects grammar, removes some fillers,
  and "cleans up" pronunciation. Post-processing can only fix what Whisper
  preserves. For truly verbatim transcription, consider:
    1. Using a verbatim-focused ASR (AssemblyAI with disfluencies=true)
    2. Adding an LLM second pass to compare audio vs Whisper output
    3. Running local Whisper with word-level timestamps + beam search

Setup:
    pip install fastapi uvicorn python-multipart openai python-dotenv numpy

Create a .env file:
    OPENAI_API_KEY=sk-your-key-here

Run:
    python server.py
"""

import os, re, tempfile, argparse

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from openai import OpenAI


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

client = None
grok_client = None
# ═══════════════════════════════════════════════════════════════════
# NUMBER → SPOKEN WORDS
# Ermis V2: "Transcribe all numbers as words."
# ═══════════════════════════════════════════════════════════════════

_ONES = [
    'zero','one','two','three','four','five','six','seven','eight','nine',
    'ten','eleven','twelve','thirteen','fourteen','fifteen','sixteen',
    'seventeen','eighteen','nineteen'
]
_TENS = ['','','twenty','thirty','forty','fifty','sixty','seventy','eighty','ninety']
_ORDINALS = {
    '1st': 'first', '2nd': 'second', '3rd': 'third', '4th': 'fourth',
    '5th': 'fifth', '6th': 'sixth', '7th': 'seventh', '8th': 'eighth',
    '9th': 'ninth', '10th': 'tenth', '11th': 'eleventh', '12th': 'twelfth',
    '13th': 'thirteenth', '14th': 'fourteenth', '15th': 'fifteenth',
    '16th': 'sixteenth', '17th': 'seventeenth', '18th': 'eighteenth',
    '19th': 'nineteenth', '20th': 'twentieth', '21st': 'twenty-first',
    '22nd': 'twenty-second', '23rd': 'twenty-third',
    '30th': 'thirtieth', '31st': 'thirty-first',
    '40th': 'fortieth', '50th': 'fiftieth', '60th': 'sixtieth',
    '70th': 'seventieth', '80th': 'eightieth', '90th': 'ninetieth',
    '100th': 'one hundredth',
}

def int_to_words(n: int) -> str:
    if n < 0:
        return 'negative ' + int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        r = ('-' + _ONES[n % 10]) if n % 10 else ''
        return _TENS[n // 10] + r
    if n < 1000:
        r = (' ' + int_to_words(n % 100)) if n % 100 else ''
        return _ONES[n // 100] + ' hundred' + r
    if n < 1_000_000:
        r = (' ' + int_to_words(n % 1000)) if n % 1000 else ''
        return int_to_words(n // 1000) + ' thousand' + r
    if n < 1_000_000_000:
        r = (' ' + int_to_words(n % 1_000_000)) if n % 1_000_000 else ''
        return int_to_words(n // 1_000_000) + ' million' + r
    return str(n)


def expand_ordinals(text: str) -> str:
    """Replace ordinal digit forms (1st, 2nd, 3rd...) with words."""
    def repl(m):
        key = m.group(0).lower()
        if key in _ORDINALS:
            return _ORDINALS[key]
        num_part = re.match(r'(\d+)', key)
        if num_part:
            return int_to_words(int(num_part.group(1))) + 'th'
        return m.group(0)
    return re.sub(r'\b\d+(?:st|nd|rd|th)\b', repl, text, flags=re.I)


def expand_numbers(text: str) -> str:
    """Replace digit sequences with spoken word form."""
    text = expand_ordinals(text)
    return re.sub(r'\b\d+\b', lambda m: int_to_words(int(m.group(0))), text)


# ═══════════════════════════════════════════════════════════════════
# ERMIS V2 POST-PROCESSING PIPELINE
# ═══════════════════════════════════════════════════════════════════

# --- Symbols → Words ---
# Space on BOTH sides so adjacent digits get proper word boundaries
# for the number expansion step. "$50" → " dollars 50" → " dollars fifty"
SYMBOL_MAP = [
    ('$', ' dollars '), ('%', ' percent '), ('&', ' and '),
    ('€', ' euros '),   ('£', ' pounds '),  ('+', ' plus '),
    ('=', ' equals '),  ('@', ' at '),
]

# --- Backchannel Corrections (Module 2) ---
# These are the ONLY correct Ermis V2 spellings. Rules 12-26.
# Ordered longest-first to avoid partial matches.
# CER grading: every character matters (Rule 11).
BACKCHANNEL_FIXES = [
    # Rule 12: Mouth closed agreement → mm-hm
    # Wrong: mmhm, mm-hmm, mhmm, mmh, mhm, mm hmm
    (r'\b(mm-hmm|mhmm|mmhm|mm hmm|mmh|mhm|m-hm|mmhmm|mm-hmmm*)\b', 'mm-hm'),
    # Rule 13: Mouth open agreement → uh-huh (always hyphenated)
    # Wrong: "uh huh", "uhuh"
    (r'\b(uh huh|uhuh|uh-ha|uhhuh|uh-hah|uh hah)\b',                 'uh-huh'),
    # Rule 15: Mouth open disagreement → nuh-huh
    # Wrong: "nuh-uh", "nuh huh", "nuh uh"
    (r'\b(nuh-uh|nuh uh|nuh huh|nuhuh|nuh-huh-uh)\b',                'nuh-huh'),
    # Rule 14: Mouth closed disagreement → mm-mm (hyphenated)
    # "uh-uh" and "uh uh" are also disagreement variants → mm-mm
    (r'\b(mm mm|uh-uh|uh uh|mm-mmm+)\b',                              'mm-mm'),
    # Rule 16: Thinking/considering → hmm (exactly two m's after h)
    # Wrong: "hm" (too short), "hmmm"/"hmmmm" (too many m's),
    #         "mm"/"mmm" standalone (wrong start letter)
    # IMPORTANT: (?<!-) prevents matching "hm" inside "mm-hm" (which is correct)
    (r'\b(hmmm+)\b',                                                   'hmm'),
    (r'\b(?<!-)hm\b',                                                  'hmm'),
    # Standalone mm/mmm (no h) when used as thinking → hmm
    # (Rule 16 says "mm" and "mmm" are wrong for thinking)
    # (?<!-) prevents matching inside "mm-mm" (which is correct mm-mm disagree)
    # (?<!m) prevents matching "mm" inside longer "mmm" words
    (r'\bmmm+\b',                                                      'hmm'),
    (r'(?<![-m])\bmm\b(?!-)',                                          'hmm'),
    # Rule 18: Hesitation nasal (closed lip) → um (NEVER umm/uhm)
    (r'\b(umm+|uhm+|ummm+)\b',                                        'um'),
    # Rule 17: Hesitation open vowel → uh (NEVER uhh/uhhh)
    # Rule 23: Never add extra letters for extended sounds
    (r'\b(uhh+)\b',                                                    'uh'),
    # Rule 19: Surprise/realization (rhymes with "owe") → oh
    # Extended "ohh" is still oh (Rule 23: no extra letters)
    (r'\b(ohh)\b',                                                     'oh'),
    # Rule 20: Excitement/impressed (rhymes with "food") → ooh
    # Wrong: ohh, oooh. Extended oh-sounds with 3+ h's = excitement
    (r'\b(oooh+|ohhh+)\b',                                            'ooh'),
    # Rule 9: ok — ALWAYS "ok", never "okay" or "o.k." Non-negotiable.
    (r'\bokay\b',                                                      'ok'),
    (r'\bo\.k\.?\b',                                                   'ok'),
]

# --- Laughter → [laughter] ---
LAUGHTER_RE = re.compile(
    r'\b(ha\s*ha(\s*ha)*|heh\s*heh(\s*heh)*|haha+|hehe+|'
    r'laughs?|laughing|chuckles?|chuckling|giggles?|giggling|snickers?)\b', re.I)

# --- Non-Lexical Vocal Sounds → [hn] ---
# Ermis V2: cough, sigh, sneeze, throat-clear, yawn, lip-smack, groan, cry, humming
# [laughter] is SEPARATE — never fold into [hn]
NON_LEXICAL_RE = re.compile(
    r'\b(coughing?|coughs?|sighs?|sighing|sneezes?|sneezing|'
    r'throat.?clear(?:s|ing)?|yawn(?:s|ing)?|'
    r'lip.?smack(?:s|ing)?|groan(?:s|ing)?|'
    r'cr(?:y|ies|ying)|humming|hums?|whimper(?:s|ing)?|'
    r'gasp(?:s|ing)?|hiccup(?:s|ping)?)\b', re.I)

# --- Audio Artifact patterns Whisper might describe ---
ARTIFACT_RE = re.compile(
    r'\b(static\s*burst|feedback|squeal(?:ing)?|glitch(?:es|ing)?)\b', re.I)

# --- Protected tag pattern — never modify text inside these ---
TAG_RE = re.compile(
    r'(\[laughter\]|\[hn\]|\[artifact\]|\[bg\]|\[fp\]'
    r'|\(\(.*?\)\)|\{\{.*?\}\}'
    r'|</?s\d+>|</?ol>|<ct>|<ga>|<na>|<ns>|<nt>|<sc>)',
    re.I
)

# --- Extended word normalization ---
# Ermis V2: "Do not transcribe extra letters to represent extended words."
EXTENDED_WORD_RE = re.compile(r'\b(\w*?)(\w)\2{2,}(\w*)\b')

# Words where double letters are correct
DOUBLE_LETTER_WORDS = {
    'good', 'cool', 'feel', 'see', 'too', 'food', 'need', 'been', 'free',
    'keep', 'feet', 'mood', 'door', 'poor', 'soon', 'book', 'look', 'took',
    'room', 'miss', 'kiss', 'will', 'tell', 'well', 'call', 'fall', 'tall',
    'ball', 'hell', 'bell', 'full', 'pull', 'roll', 'all', 'off', 'odd',
    'add', 'ill', 'egg', 'err', 'buzz', 'jazz', 'less', 'mess', 'pass',
    'bass', 'mass', 'loss', 'boss', 'toss', 'happy', 'silly', 'funny',
    'sorry', 'pretty', 'really', 'hello', 'yellow', 'follow', 'borrow',
    'tomorrow', 'coffee', 'toffee', 'committee', 'latte', 'still', 'small',
    'ooh',  # R20: excitement backchannel — preserve double-o
}

def normalize_extended_words(text: str) -> str:
    """Collapse repeated letters (3+) to normal spelling."""
    def _fix(m):
        prefix, char, suffix = m.group(1), m.group(2), m.group(3)
        candidate_single = prefix + char + suffix
        candidate_double = prefix + char + char + suffix
        if candidate_double.lower() in DOUBLE_LETTER_WORDS:
            return candidate_double
        return candidate_single
    return EXTENDED_WORD_RE.sub(_fix, text)


def protect_and_process(text: str, fn) -> str:
    """Split on protected tags, apply fn only to plain-text segments."""
    parts = TAG_RE.split(text)
    result = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            result.append(part)
        else:
            result.append(fn(part))
    return ''.join(result)


# --- Whisper bracket removal ---
# Whisper outputs sounds in multiple formats:
#   Brackets:     [Music], [Laughter], [Cough]
#   Parentheses:  (coughing), (laughing), (sighing)
#   Asterisks:    *laughs*, *coughs*
#   Plain text:   "laughing", "coughing" (handled by LAUGHTER_RE / NON_LEXICAL_RE)
# Map all to Ermis V2 tags.

WHISPER_BRACKET_MAP = {
    # Rule 33: <ns> = sound but no speech. Music/noise without speech qualifies.
    'music':     '<ns>',
    'noise':     '<ns>',
    # Rule 36: <na> = no audio signal at all
    'silence':   '<na>',       # true silence = no audio
    'blank audio': '<na>',
    'no audio':    '<na>',
    # Rule 27: [laughter] for actual laughter — its own tag, never [hn]
    'laughter':  '[laughter]',
    'laughing':  '[laughter]',
    'laughs':    '[laughter]',
    'chuckling': '[laughter]',
    'chuckles':  '[laughter]',
    'giggling':  '[laughter]',
    'giggles':   '[laughter]',
    # Module 3a: V2 retired individual sound tags → all [hn]
    # [cough], [sigh], [throat-clear], [sneeze], [lip-smack] are retired.
    # <hum> is retired. All become [hn].
    'applause':       '[hn]',
    'coughing':       '[hn]',
    'cough':          '[hn]',
    'coughs':         '[hn]',
    'sigh':           '[hn]',
    'sighing':        '[hn]',
    'sighs':          '[hn]',
    'sneezing':       '[hn]',
    'sneeze':         '[hn]',
    'sneezes':        '[hn]',
    'throat clearing':'[hn]',
    'throat-clearing':'[hn]',
    'throat clear':   '[hn]',
    'yawning':        '[hn]',
    'yawn':           '[hn]',
    'groaning':       '[hn]',
    'groan':          '[hn]',
    'groans':         '[hn]',
    'crying':         '[hn]',
    'humming':        '[hn]',
    'hums':           '[hn]',
    'breathing':      '[hn]',
    'breath':         '[hn]',
    'lip smacking':   '[hn]',
    'lip-smacking':   '[hn]',
    'gasping':        '[hn]',
    'gasp':           '[hn]',
    'whimpering':     '[hn]',
    # Rule 31-32: unintelligible = (())
    'inaudible':       '(())',
    'unintelligible':  '(())',
    'indistinct':      '(())',
    'unclear':         '(())',
    # Rule 44: non-target language
    'foreign language':  '<nt>',
    'speaking foreign language': '<nt>',
    # Rule 30: brief technical noise = [artifact]
    'static':       '[artifact]',
    'beep':         '[artifact]',
    'beeping':      '[artifact]',
    'click':        '[artifact]',
    'clicking':     '[artifact]',
    'pop':          '[artifact]',
    'popping':      '[artifact]',
    # Module 3a: [bg] = anything from unidentifiable speaker
    'background noise':  '[bg]',
    'background speech': '[bg]',
    'background voices': '[bg]',
    'crowd noise':       '[bg]',
    'chatter':           '[bg]',
}


def convert_whisper_annotations(text: str) -> str:
    """
    Convert ALL Whisper sound annotations to Ermis tags.
    Handles three formats Whisper uses:
      1. Square brackets: [Music], [Laughter], [Coughing]
      2. Parentheses: (coughing), (laughing), (sighing)
      3. Asterisks: *laughs*, *coughs*, *sighing*
    """
    def repl(m):
        content = m.group(1).lower().strip()
        return WHISPER_BRACKET_MAP.get(content, m.group(0))

    # Format 1: [Music], [Laughter], [Coughing]
    text = re.sub(r'\[([A-Za-z\s-]+)\]', repl, text)

    # Format 2: (coughing), (laughing), (sighing)
    # Only match known sound descriptions, not (()) or ((guess))
    text = re.sub(r'\(([A-Za-z\s-]+)\)', repl, text)

    # Format 3: *laughs*, *coughs*, *sighing*
    text = re.sub(r'\*([A-Za-z\s-]+)\*', repl, text)

    return text


# --- V2 Retired Tags ---
# Module 4c: V2 removed <ws>, <pws>, <lv>, <sg>, <ls>.
# Whispered, low-voice, and sung speech = ordinary speech now.
# If these appear (from older systems or custom prompts), strip them.
V2_RETIRED_TAGS_RE = re.compile(
    r'</?(?:ws|pws|lv|sg|ls|hum)>',
    re.I
)

# Module 3a: V2 retired individual sound tags.
# [cough], [sigh], [throat-clear], [sneeze], [lip-smack] → [hn]
V2_RETIRED_SOUND_TAGS = {
    '[cough]':        '[hn]',
    '[sigh]':         '[hn]',
    '[throat-clear]': '[hn]',
    '[sneeze]':       '[hn]',
    '[lip-smack]':    '[hn]',
    '[yawn]':         '[hn]',
    '[groan]':        '[hn]',
    '[cry]':          '[hn]',
    '[humming]':      '[hn]',
    '[breathing]':    '[hn]',
    '[gasp]':         '[hn]',
}


def convert_retired_tags(text: str) -> str:
    """
    Module 3a + 4c: Convert V2-retired tags to their replacements.
    - Retired sound tags [cough] etc. → [hn]
    - Retired style tags <ws> <pws> <lv> <sg> <ls> → removed (transcribe as speech)
    - <hum> → [hn]
    """
    # Replace retired sound tags with [hn]
    for old_tag, new_tag in V2_RETIRED_SOUND_TAGS.items():
        text = text.replace(old_tag, new_tag)

    # Remove retired style/structure tags entirely
    text = V2_RETIRED_TAGS_RE.sub('', text)

    # <hum> → [hn] (V2 change: humming is now [hn])
    text = re.sub(r'<hum>', '[hn]', text, flags=re.I)

    return text


def apply_ermis(raw: str) -> str:
    """
    Full Ermis V2 spoken-form post-processing pipeline.

    Module 1 — Spoken Form Fundamentals:
      Lowercase, no punctuation (keep apostrophes + hyphens), numbers as words.

    Module 2 — Backchannels & Filled Pauses:
      Normalize to exact Ermis spellings.

    Module 3 — Tags:
      [laughter], [hn], [fp], [bg], [artifact], (()), and whole-clip tags.

    Module 4 — Multi-Speaker & Edge Cases:
      Speaker tags, overlap, truncation hyphens.
    """
    if not raw or not raw.strip():
        return '<ns>'

    t = raw.strip()

    # ── Step 0a: Convert Whisper sound annotations ──
    # Handles [Music], (coughing), *laughs* → Ermis tags
    t = convert_whisper_annotations(t)

    # ── Step 0b: Convert V2-retired tags ──
    # [cough]→[hn], [sigh]→[hn], <ws>→removed, <hum>→[hn], etc.
    t = convert_retired_tags(t)

    # Check if entire output is now a discard tag
    if t.strip() in DISCARD_TAGS:
        return t.strip()

    # ── Step 1: Lowercase ──
    t = t.lower()

    # ── Step 2: Expand currency/symbol tokens → words ──
    for sym, word in SYMBOL_MAP:
        t = t.replace(sym, word)

    # ── Step 3: Numbers → spoken words ──
    t = protect_and_process(t, expand_numbers)

    # ── Step 4: Normalize extended/stretched words ──
    t = protect_and_process(t, normalize_extended_words)

    # ── Step 5: Tag laughter ──
    # Module 3a: [laughter] is its OWN tag, never folded into [hn]
    t = protect_and_process(t, lambda s: LAUGHTER_RE.sub('[laughter]', s))

    # ── Step 6: Tag non-lexical vocal sounds ──
    # Module 3a V2: [cough],[sigh],[throat-clear],[sneeze],[lip-smack] all retired → [hn]
    # [hn] covers: cough, sigh, throat-clear, sneeze, lip-smack, yawn, cry, groan, humming
    # NOT normal breathing. NOT laughter (that's [laughter]).
    t = protect_and_process(t, lambda s: NON_LEXICAL_RE.sub('[hn]', s))

    # ── Step 7: Tag audio artifacts ──
    # Module 3a: [artifact] = brief technical noise (pop, click, static burst)
    # NOT garbled audio (that's <ga>)
    t = protect_and_process(t, lambda s: ARTIFACT_RE.sub('[artifact]', s))

    # ── Step 7b: Detect background speech/sounds ──
    # Module 3a: [bg] = ANYTHING from an unidentifiable speaker
    # Not just speech — background laughter, coughing, non-lexical sounds included.
    # Non-target language from a background speaker takes [bg], not <nt>.
    # Whisper sometimes writes "background voice says..." or "someone in background..."
    def tag_background(s):
        # Match "background [speech/voice/noise/etc]" descriptions
        s = re.sub(
            r'\b(?:background\s+(?:voice|speech|noise|sound|talk(?:ing)?|'
            r'chatter|conversation|music|laughter|singing))\b',
            '[bg]', s, flags=re.I
        )
        # Match "someone in the background [says/speaks/talks]..."
        s = re.sub(
            r'\bsomeone\s+in\s+(?:the\s+)?background\b',
            '[bg]', s, flags=re.I
        )
        return s
    t = protect_and_process(t, tag_background)

    # ── Step 8: Normalize backchannels ──
    for pattern, replacement in BACKCHANNEL_FIXES:
        t = protect_and_process(
            t, lambda s, p=pattern, r=replacement: re.sub(p, r, s, flags=re.I)
        )

    # ── Step 9: Strip illegal punctuation ──
    # Keep: apostrophes (contractions), hyphens (truncations/compounds)
    # Rule 46: Letter sequences keep periods: "t. o. r." (single letter + period + space)
    # Rule 7: No commas, exclamation, question marks, semicolons, colons, quotes
    def strip_punct(s):
        # Remove commas, exclamation, question, semicolon, colon, all quote types
        s = re.sub(r'[,!?;:\u2019\u2018\u201c\u201d\u2014\u2013\u2026\u00ab\u00bb]', '', s)
        # Also remove straight double quotes
        s = s.replace('"', '')

        # Protect letter-sequence periods FIRST by replacing with placeholder
        # Rule 46: individual letters take period then space: "t. o. r."
        # But NOT after one-letter words like "i" (the pronoun)
        # Pattern: single letter (not "i") followed by period
        PLACEHOLDER = '\ue000'  # Unicode private-use char as placeholder
        s = re.sub(r'\b([a-hj-z])\.', r'\1' + PLACEHOLDER, s)

        # Now remove all remaining periods (sentence-final, mid-sentence, etc.)
        s = s.replace('.', '')

        # Restore letter-sequence periods from placeholder
        s = s.replace(PLACEHOLDER, '.')

        return s

    t = protect_and_process(t, strip_punct)

    # ── Step 9b: Add periods to standalone single letters (Rule 46) ──
    # "spell it t o r" → "spell it t. o. r."
    # Rule 46: Individual letters take a period then a space.
    # Exclude one-letter words: "i" (pronoun) — "a" CAN be part of a
    # letter sequence (e.g., "a. l. v. a. r. e. z.") so include it there.
    # Detect: a run of 2+ single letters separated by spaces.
    def add_letter_periods(s):
        def repl_seq(m):
            letters = m.group(0).split()
            return ' '.join(l + '.' for l in letters)
        s = re.sub(
            r'(?<![\w-])([a-z] ){1,}[a-z](?![\w-])',
            repl_seq,
            s
        )
        return s
    t = protect_and_process(t, add_letter_periods)

    # ── Step 10: Collapse multiple spaces ──
    t = re.sub(r'\s+', ' ', t).strip()

    # ── Step 11: Final ok pass ──
    t = re.sub(r'\bokay\b', 'ok', t)
    t = re.sub(r'\bo\.k\.?\b', 'ok', t)

    # ── Step 12: Deduplicate consecutive identical tags ──
    # Module 3b: Multiple identical sounds in a row → single tag only.
    t = re.sub(r'(\[hn\])(\s+\[hn\])+', '[hn]', t)
    t = re.sub(r'(\[laughter\])(\s+\[laughter\])+', '[laughter]', t)
    t = re.sub(r'(\[fp\])(\s+\[fp\])+', '[fp]', t)
    t = re.sub(r'(\[artifact\])(\s+\[artifact\])+', '[artifact]', t)
    t = re.sub(r'(\[bg\])(\s+\[bg\])+', '[bg]', t)

    # ── Step 13: Final cleanup ──
    t = re.sub(r'\s+', ' ', t).strip()

    # If nothing left after processing, it's no-speech
    if not t:
        return '<ns>'

    return t


def get_save_state(text: str) -> tuple[str, str]:
    """
    Returns (state, discard_reason).

    Ermis V2 Save States:
      Good:    Any audio with speech, non-lexical sounds, or laughter
               Rule 3: A clip containing ONLY a non-lexical vocal sound
               ([hn] or [laughter]) is still GOOD.
      Discard: Only when the ENTIRE transcription is a single discard tag.
               Rule 32: (()) alone → discard (unintelligible-speech)
               Rule 34: <ga> alone → discard (garbled-audio)
               Rule 36: <na> alone → discard (no-audio)
               Rule 4/33: <ns> alone → discard (no-speech, absolute silence)
               Rule 44: <nt> alone → discard (non-target-language)
               Rule 45: <sc> alone → discard (sensitive-content)
    """
    s = text.strip()
    if s == '(())':       return 'discard', 'unintelligible-speech'
    if s == '<na>':       return 'discard', 'no-audio'
    if s == '<ns>':       return 'discard', 'no-speech'
    if s == '<ga>':       return 'discard', 'garbled-audio'
    if s == '<nt>':       return 'discard', 'non-target-language'
    if s == '<sc>':       return 'discard', 'sensitive-content'
    # Rule 3: Non-lexical only ([hn], [laughter], [artifact]) → Good
    # Rule 37: A clip containing only a non-lexical vocal sound = just tag, Good
    return 'good', ''


# ═══════════════════════════════════════════════════════════════════
# SYLLABIC / PHONETIC ANALYSIS
# Converts words to approximate phonetic syllable representations.
# Used to classify backchannels and detect what Whisper might have
# misheard — e.g. "him" might really be "hmm", "mom" might be "mm-hm"
# ═══════════════════════════════════════════════════════════════════

# IPA-lite phonetic mappings for common patterns
PHONETIC_MAP = {
    # Vowel sounds
    'ee': 'iː', 'ea': 'iː', 'oo': 'uː', 'ou': 'aʊ', 'ow': 'aʊ',
    'oi': 'ɔɪ', 'oy': 'ɔɪ', 'ai': 'eɪ', 'ay': 'eɪ', 'au': 'ɔː',
    'aw': 'ɔː', 'ie': 'aɪ', 'igh': 'aɪ',
    'th': 'θ', 'sh': 'ʃ', 'ch': 'tʃ', 'ph': 'f', 'wh': 'w',
    'ng': 'ŋ', 'ck': 'k', 'gh': '', 'kn': 'n', 'wr': 'r',
}

# Backchannel phonetic signatures — what they SOUND like
BACKCHANNEL_PHONETICS = {
    'mm-hm':   {'syllables': 'mm·hm', 'phonetic': 'm̩.hm̩', 'features': 'nasal-closed, pitch-rise-fall'},
    'uh-huh':  {'syllables': 'uh·huh', 'phonetic': 'ʌ.hʌ', 'features': 'open-vowel, glottal'},
    'hmm':     {'syllables': 'hmm', 'phonetic': 'hm̩ː', 'features': 'aspirated-nasal, level-pitch'},
    'uh':      {'syllables': 'uh', 'phonetic': 'ʌː', 'features': 'open-mid-vowel, short'},
    'um':      {'syllables': 'um', 'phonetic': 'ʌm', 'features': 'open-vowel+nasal-close'},
    'oh':      {'syllables': 'oh', 'phonetic': 'oʊ', 'features': 'mid-back-round, surprise-intonation'},
    'ooh':     {'syllables': 'ooh', 'phonetic': 'uː', 'features': 'close-back-round, excitement-intonation'},
    'mm-mm':   {'syllables': 'mm·mm', 'phonetic': 'm̩.m̩', 'features': 'nasal-closed, pitch-fall-rise'},
    'nuh-huh': {'syllables': 'nuh·huh', 'phonetic': 'nʌ.hʌ', 'features': 'alveolar-nasal+open-vowel'},
}


def syllabify(word: str) -> str:
    """
    Break a word into approximate syllable representation.
    Uses simple rules: vowel clusters form syllable nuclei.
    Returns syllable string with · separators.
    """
    word = word.lower().strip()
    if not word:
        return ''

    vowels = set('aeiouy')
    syllables = []
    current = ''
    prev_vowel = False

    for i, ch in enumerate(word):
        current += ch
        is_vowel = ch in vowels

        if is_vowel:
            prev_vowel = True
        elif prev_vowel:
            remaining = word[i+1:]
            if any(c in vowels for c in remaining):
                syllables.append(current[:-1])
                current = ch
            prev_vowel = False

    if current:
        syllables.append(current)

    return '·'.join(syllables) if syllables else word


def phonetic_approx(word: str) -> str:
    """
    Generate an approximate IPA-lite phonetic representation.
    Not full IPA — just enough to distinguish backchannels and
    catch Whisper misidentifications.
    """
    word = word.lower().strip()
    if not word:
        return ''

    if word in BACKCHANNEL_PHONETICS:
        return BACKCHANNEL_PHONETICS[word]['phonetic']

    bc_map = {
        'mmhm': 'm̩.hm̩', 'mhmm': 'm̩.hm̩', 'mm-hmm': 'm̩.hm̩ː',
        'mmhmm': 'm̩.hm̩ː', 'uh huh': 'ʌ.hʌ', 'uhuh': 'ʌ.hʌ',
        'hm': 'hm̩', 'hmmm': 'hm̩ːː', 'uhh': 'ʌːː', 'umm': 'ʌm̩ː',
        'uhm': 'ʌm', 'ohh': 'oʊː', 'oooh': 'uːː', 'ohhh': 'oːː',
        'nuh-uh': 'nʌ.ʌ', 'nuh uh': 'nʌ.ʌ',
    }
    if word in bc_map:
        return bc_map[word]

    result = ''
    i = 0
    while i < len(word):
        if i + 2 <= len(word):
            di = word[i:i+2]
            if di in PHONETIC_MAP:
                result += PHONETIC_MAP[di]
                i += 2
                continue
        if i + 3 <= len(word):
            tri = word[i:i+3]
            if tri in PHONETIC_MAP:
                result += PHONETIC_MAP[tri]
                i += 3
                continue
        ch = word[i]
        simple = {
            'a': 'æ', 'e': 'ɛ', 'i': 'ɪ', 'o': 'ɒ', 'u': 'ʌ',
            'b': 'b', 'c': 'k', 'd': 'd', 'f': 'f', 'g': 'ɡ',
            'h': 'h', 'j': 'dʒ', 'k': 'k', 'l': 'l', 'm': 'm',
            'n': 'n', 'p': 'p', 'q': 'kw', 'r': 'ɹ', 's': 's',
            't': 't', 'v': 'v', 'w': 'w', 'x': 'ks', 'y': 'j',
            'z': 'z',
        }
        result += simple.get(ch, ch)
        i += 1

    return result


def classify_sound_phonetically(word: str, duration_ms: float = 0) -> dict:
    """
    Analyze a word/sound phonetically and suggest what it might be
    in Ermis V2 terms (backchannel, [hn], [laughter], regular word).
    """
    word = word.lower().strip()
    if not word:
        return {'syllabic': '', 'phonetic': '', 'likely_category': 'empty',
                'suggested_ermis': '', 'confidence': 'high'}

    syl = syllabify(word)
    pho = phonetic_approx(word)

    bc_exact = {
        'mm-hm': 'mm-hm', 'mmhm': 'mm-hm', 'mhmm': 'mm-hm', 'mm-hmm': 'mm-hm',
        'mmhmm': 'mm-hm', 'mmh': 'mm-hm', 'mhm': 'mm-hm',
        'uh-huh': 'uh-huh', 'uh huh': 'uh-huh', 'uhuh': 'uh-huh',
        'hmm': 'hmm', 'hm': 'hmm', 'hmmm': 'hmm',
        'uh': 'uh', 'uhh': 'uh', 'uhhh': 'uh',
        'um': 'um', 'umm': 'um', 'uhm': 'um', 'ummm': 'um',
        'oh': 'oh', 'ohh': 'oh',
        'ooh': 'ooh', 'oooh': 'ooh', 'ohhh': 'ooh',
        'mm-mm': 'mm-mm', 'mm mm': 'mm-mm',
        'nuh-huh': 'nuh-huh', 'nuh-uh': 'nuh-huh', 'nuh huh': 'nuh-huh',
        'okay': 'ok', 'ok': 'ok',
    }
    if word in bc_exact:
        return {
            'syllabic': syl, 'phonetic': pho,
            'likely_category': 'backchannel',
            'suggested_ermis': bc_exact[word],
            'confidence': 'high',
        }

    sounds_like_bc = {
        'mom': 'mm-hm', 'him': 'hmm', 'hum': 'hmm', 'hun': 'hmm',
        'mmm': 'hmm', 'mm': 'hmm', 'ha': '[laughter]',
        'haha': '[laughter]', 'hehe': '[laughter]',
    }
    if word in sounds_like_bc:
        return {
            'syllabic': syl, 'phonetic': pho,
            'likely_category': 'possible_backchannel',
            'suggested_ermis': sounds_like_bc[word],
            'confidence': 'medium',
            'note': f'Whisper wrote "{word}" but phonetically similar to {sounds_like_bc[word]}',
        }

    if re.match(r'^(ha)+$|^(he)+$|^(ho)+$', word):
        return {
            'syllabic': syl, 'phonetic': pho,
            'likely_category': 'laughter',
            'suggested_ermis': '[laughter]',
            'confidence': 'high',
        }

    non_lex = {'cough', 'sigh', 'sneeze', 'yawn', 'groan', 'gasp', 'hiccup'}
    if word in non_lex:
        return {
            'syllabic': syl, 'phonetic': pho,
            'likely_category': 'non_lexical',
            'suggested_ermis': '[hn]',
            'confidence': 'high',
        }

    return {
        'syllabic': syl, 'phonetic': pho,
        'likely_category': 'word',
        'suggested_ermis': word,
        'confidence': 'high',
    }


def analyze_transcript_phonetically(text: str, segments: list = None) -> list:
    """
    Analyze an entire transcript word-by-word with phonetic/syllabic breakdown.
    """
    words = text.split()
    results = []
    for w in words:
        if re.match(r'^\[.*\]$|^\(\(.*\)\)$|^<.*>$|^\{\{.*\}\}$', w):
            results.append({
                'word': w, 'syllabic': w, 'phonetic': w,
                'likely_category': 'tag', 'suggested_ermis': w,
                'confidence': 'high',
            })
        else:
            analysis = classify_sound_phonetically(w)
            analysis['word'] = w
            results.append(analysis)
    return results


# ═══════════════════════════════════════════════════════════════════
# AUDIO UTILITIES
# ═══════════════════════════════════════════════════════════════════

def find_ffmpeg() -> str:
    """Find ffmpeg binary."""
    import subprocess
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for ff in ['ffmpeg', os.path.join(script_dir, 'ffmpeg.exe'),
               os.path.join(script_dir, 'ffmpeg')]:
        try:
            subprocess.run([ff, '-version'], capture_output=True, timeout=5)
            return ff
        except Exception:
            continue
    return 'ffmpeg'  # fallback


def speed_up_audio(input_path: str, speed: float, output_path: str) -> bool:
    """
    Speed up audio using ffmpeg atempo filter WITH pitch correction.
    """
    import subprocess
    ff = find_ffmpeg()
    try:
        filters = []
        remaining = speed
        while remaining > 2.0:
            filters.append('atempo=2.0')
            remaining /= 2.0
        if remaining > 0.5:
            filters.append(f'atempo={remaining}')
        filter_str = ','.join(filters) if filters else 'atempo=1.0'

        cmd = [ff, '-y', '-i', input_path,
               '-filter:a', filter_str,
               '-ar', '44100', '-ac', '1',
               output_path,
               '-loglevel', 'quiet']
        r = subprocess.run(cmd, capture_output=True, timeout=60)
        return r.returncode == 0 and os.path.exists(output_path)
    except Exception:
        return False


def get_audio_duration(path: str) -> float:
    """Get duration in seconds using ffprobe."""
    import subprocess
    ff = find_ffmpeg().replace('ffmpeg', 'ffprobe')
    try:
        cmd = [ff, '-v', 'quiet', '-show_entries', 'format=duration',
               '-of', 'csv=p=0', path]
        r = subprocess.run(cmd, capture_output=True, timeout=10, text=True)
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def words_per_second(text: str, duration_sec: float) -> float:
    """Calculate words per second for hallucination detection."""
    if duration_sec <= 0:
        return 0.0
    clean = re.sub(r'\[.*?\]|\(\(.*?\)\)|<.*?>', '', text).strip()
    words = [w for w in clean.split() if w]
    return len(words) / duration_sec


# ═══════════════════════════════════════════════════════════════════
# ACOUSTIC ANALYSIS
# ═══════════════════════════════════════════════════════════════════

def load_wav_mono(path: str, target_sr: int = 16000):
    import subprocess
    ff = find_ffmpeg()
    try:
        cmd = [ff, '-y', '-i', path, '-ar', str(target_sr),
               '-ac', '1', '-f', 's16le', '-loglevel', 'quiet', '-']
        r = subprocess.run(cmd, capture_output=True, timeout=30)
        if r.stdout:
            samples = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
            return samples, target_sr
    except Exception:
        pass
    return None, target_sr


def estimate_gender(audio: np.ndarray, sr: int) -> str:
    """F0 autocorrelation → msv / fsv / unknown."""
    frame_len  = int(0.04 * sr)
    hop_len    = int(0.01 * sr)
    min_period = int(sr / 300)
    max_period = int(sr / 70)
    f0s = []
    for i in range(0, len(audio) - frame_len, hop_len):
        frame = audio[i:i+frame_len]
        if float(np.sqrt(np.mean(frame**2))) < 0.01:
            continue
        corr = np.correlate(frame, frame, mode='full')[len(frame)-1:]
        corr /= (corr[0] + 1e-10)
        search = corr[min_period:max_period]
        if not len(search):
            continue
        peak = int(np.argmax(search)) + min_period
        if corr[peak] > 0.45:
            f0s.append(sr / peak)
    if len(f0s) < 5:
        return 'unknown'
    med = float(np.median(f0s))
    if med < 165: return 'msv'
    if med < 265: return 'fsv'
    return 'unknown'


def estimate_speakers(audio: np.ndarray, sr: int) -> int:
    """Spectral centroid spread heuristic → 1 or 2."""
    frame_len = int(0.025 * sr)
    hop_len   = int(0.010 * sr)
    frames = [audio[i:i+frame_len] for i in range(0, len(audio)-frame_len, hop_len)]
    if not frames:
        return 1
    energies = np.sqrt(np.mean(np.array([f**2 for f in frames]), axis=1))
    threshold = float(np.percentile(energies, 30))
    centroids = []
    for i, frame in enumerate(frames):
        if energies[i] < threshold:
            continue
        fft   = np.abs(np.fft.rfft(frame))
        freqs = np.fft.rfftfreq(len(frame), 1/sr)
        if fft.sum() > 0:
            centroids.append(float(np.average(freqs, weights=fft)))
    if len(centroids) < 2:
        return 1
    spread = float(np.std(centroids))
    mean_c = float(np.mean(centroids))
    return 2 if mean_c > 0 and (spread / mean_c) > 0.55 else 1


# ═══════════════════════════════════════════════════════════════════
# WHISPER PROMPT
# ═══════════════════════════════════════════════════════════════════

WHISPER_PROMPT = (
    "Transcribe exactly what is said, word for word, verbatim. "
    "Do NOT correct grammar. Do NOT fix pronunciation. Do NOT clean up speech. "
    "Keep all filler words: um, uh, hmm, uh-huh, mm-hm, oh, ooh. "
    "Keep all hesitations, repetitions, false starts, and self-corrections. "
    "Keep non-standard grammar exactly as spoken: 'he don't' stays 'he don't'. "
    "Keep informal contractions: gonna, wanna, gotta, gimme, lemme, whatcha, c'mon. "
    "Include laughter sounds as 'haha' or 'laughing'. "
    "Include non-verbal sounds: coughing, sighing, sneezing. "
    "Keep stutters and truncations: 'I w- I want', 'play that sh- song'. "
    "Do not omit repeated words: 'yeah yeah yeah yeah' not just 'yeah'. "
    "Transcribe every word you hear, even if it seems redundant or incorrect. "
)

WHISPER_PROMPT_BACKCHANNELS = (
    "This audio may contain very quiet or subtle sounds. Listen carefully for: "
    "mm-hm, uh-huh, hmm, uh, um, oh, ooh, mm-mm, nuh-huh. "
    "Listen for laughter (even brief chuckles), coughing, sighing, sneezing, "
    "yawning, throat clearing, groaning, humming. "
    "Listen for brief sounds like clicks, pops, static. "
    "If you hear ANY sound at all, transcribe it. Even a single 'mm-hm' or sigh. "
    "Do not output empty text if there is any audible sound. "
    "Transcribe everything verbatim including all filler words and non-verbal sounds. "
)

WHISPER_PROMPT_LITERAL = (
    "Write down EXACTLY what you hear, sound by sound. "
    "Do NOT use real words if the sound isn't a real word. "
    "Spell out every sound phonetically: "
    "- Laughter: write 'hahaha' or 'hehehe' or 'heh heh' exactly as it sounds. "
    "- Cough: write 'kh kh' or 'ahem'. "
    "- Sigh: write 'hhhh' or 'haahh'. "
    "- Agreement: write 'mmhmm' or 'mm hmm' or 'uh huh' as you hear it. "
    "- Thinking: write 'hmmm' or 'mmm' as you hear it. "
    "- Hesitation: write 'uhh' or 'umm' as you hear it. "
    "- Throat clear: write 'ahem' or 'khm'. "
    "- Surprise: write 'ohh' or 'ooh'. "
    "- Clicks/pops: write '*click*' or '*pop*'. "
    "- Sneezing: write 'achoo'. "
    "- Breathing: write '*breath*'. "
    "- Any unclear mumble: write what it sounds like phonetically. "
    "Keep ALL filler sounds, pauses, stutters. Write extended sounds with extra letters: "
    "'uhhhhh', 'mmmmm', 'hahahaha'. "
    "This is a sound-for-sound literal transcription, not clean English. "
    "Transcribe EVERY audible sound, no matter how small. "
)

# Discard tags set
DISCARD_TAGS = {'<ga>', '<na>', '<ns>', '<nt>', '<sc>', '(())'}


# ═══════════════════════════════════════════════════════════════════
# ERMIS V2 ANALYSIS SYSTEM PROMPT — shared by /refine, /refine-audio, /human-refine
# ═══════════════════════════════════════════════════════════════════

ERMIS_ANALYSIS_SYSTEM_PROMPT = r"""**Role:** You are a Senior Transcription Analyst. For every audio clip, you produce exactly the fields required by the Final Assessment form: (1) the spoken-form transcription WITH ALL TAGS INLINE, (2) the number of identified speakers, (3) each speaker's gender, and (4) each speaker's nativity. Follow every rule surgically. No shortcuts, no assumptions.

You will receive a Whisper ASR transcription, phonetic analysis, and acoustic metadata. The Whisper text is NEVER ground truth — it is a reference hint only. You must correct it, adding all missing tags ([laughter], [hn], [artifact], [bg], [fp], (())), fixing backchannels to exact spellings, and rejecting hallucinated words.

## STEP 1 · AUDIO SCAN
- Pre-supplied text is ASR-generated and NON-AUTHORITATIVE.
- Any vocal sound (breath, sigh, laugh) disqualifies <ns>.
- Non-lexical only clip ([hn] or [laughter]) = save state GOOD, never discard.

## STEP 2-3 · SPEAKERS & METADATA
- Single speaker → NO speaker tags. 2+ → <s1>, <s2> in order of first appearance.
- Gender: msv / fsv / unknown. Nativity: native / nonnative / tts / unknown.

## STEP 4 · TRANSCRIPTION (Module 1)
- ALL LOWERCASE. No exceptions.
- NO punctuation except apostrophes and hyphens.
- Numbers as WORDS. Symbols as WORDS. ok NEVER okay.
- Keep grammatical errors, repetitions, self-corrections as spoken.
- Normalize mispronunciations to dictionary spelling.
- Never add extra letters (haaaate→hate).
- Truncations: hyphen at cutoff (sh-). Stuttered words: space-separated, no hyphens.
- Letter sequences: period+space (t. o. r.).

## STEP 5 · BACKCHANNELS (Module 2) — EXACT SPELLINGS ONLY
mm-hm (agree closed) | uh-huh (agree open) | um (hesitation nasal) | uh (hesitation vowel) | hmm (thinking) | oh (surprise) | ooh (excitement) | mm-mm (disagree closed) | nuh-huh (disagree open) | [fp] (unidentifiable)
- WRONG: mmhm, mm-hmm, mhmm, mmh, uh huh, uhuh, umm, uhm, uhh, hm, hmmm, mm, mmm, ohh, oooh, nuh-uh, nuh huh
- Two filled pauses → single [fp]. Compounds always hyphenated.
- Backchannels sit INLINE exactly where they occur.

## STEP 6 · TAGS (Module 3) — YOU MUST INSERT THESE
[laughter] = actual laughter. Its OWN tag, NEVER fold into [hn].
[hn] = every non-lexical vocal sound EXCEPT laughter: cough, sigh, throat-clear, sneeze, lip-smack, yawn, cry, groan, humming.
[artifact] = brief technical noise (pop, click, static). NOT garbled audio.
[bg] = anything from unidentifiable speaker.
(()) = unintelligible. ((guess)) = best guess.

TAG PLACEMENT: exactly where sound occurs. Multiple identical → single tag. Sound interrupts word → ama- [hn] -zing.

WHOLE-CLIP TAGS: <ga> <na> <ns> <nt> <sc> (()) — each stands alone as entire transcription.

## STEP 7 · MULTI-SPEAKER (Module 4)
<s1> <s2> only when 2+. Overlap: <ol>...</ol>. Unintelligible overlap: <ct>.
V2 removed <ws> <pws> <lv> <sg> <ls>.

## HALLUCINATION RESISTANCE (Rule 10)
When segments have low confidence (avg_logprob < -0.8) or >5 words/sec:
- REJECT clean ASR text. Use (()) or ((guess)).
- Check PHONETIC ANALYSIS: if word phonetically matches a backchannel, use the backchannel.
- Check duration: can those words physically be said in that time?

## ABSOLUTE RULES
1. Pre-supplied text is NEVER ground truth.
2. INSERT EVERY required non-lexical tag at exact position — [laughter], [hn], [artifact], [bg].
3. Non-lexical only = [hn] or [laughter], save state GOOD.
4. <ns> = ABSOLUTE SILENCE. Any vocal sound disqualifies it.
5-9. Lowercase, no illegal punct, exact backchannel spellings, ok never okay.
10. Reject clean ASR for mumbled audio.
11. CER grading: every character matters.

## OUTPUT — Return ONLY valid JSON:
{
  "analysis": {
    "step1_audio_scan": "quality, duration, content type, save state reasoning",
    "step2_speakers": "voice descriptions, count, how determined",
    "step3_metadata": "gender and nativity per speaker with reasoning",
    "step4_module1": "spoken form issues found and fixed",
    "step5_module2": "backchannels identified — list each with exact spelling",
    "step6_module3": "EVERY tag inserted — list each [laughter], [hn], [artifact], [bg], (()) with what sound and where",
    "step7_module4": "multi-speaker / overlap handling",
    "hallucination_check": "segments rejected or accepted with reasoning",
    "phonetic_check": "words reclassified based on phonetic similarity to backchannels"
  },
  "transcription": "FINAL TRANSCRIPTION WITH ALL TAGS INLINE — [laughter], [hn], [fp], [artifact], [bg], (()) must appear in this string exactly where sounds occur",
  "save_state": "good or discard",
  "discard_reason": "",
  "speakers": {"count": 1, "speakers": [{"id": 1, "gender": "msv/fsv/unknown", "nativity": "native/nonnative/tts/unknown"}]},
  "corrections_made": ["every correction: tags added, backchannels fixed, words changed, hallucinations rejected"],
  "tags_inserted": ["[laughter] — after 'oh my god'", "[hn] — before first word (cough)", "etc."],
  "triple_check": {
    "all_lowercase": true,
    "no_illegal_punct": true,
    "backchannels_exact": true,
    "all_tags_placed": true,
    "ok_not_okay": true,
    "numbers_as_words": true,
    "no_extra_letters": true,
    "speaker_tags_correct": true,
    "laughter_not_hn": true,
    "all_sounds_tagged": true,
    "no_hallucinations": true
  }
}

CRITICAL EXAMPLES — the transcription field MUST look like these:
- "[hn] my friend invited me to go eat chinese food"
- "[laughter] oh my god [laughter] that's so funny"
- "i think um [hn] that's correct"
- "mm-hm"  (clip is only agreement — complete transcription)
- "[hn]"   (clip is only a cough — complete transcription, save state Good)
- "[laughter]"  (clip is only laughter — complete transcription, save state Good)
- "play (()) music"  (partially unintelligible)
- "oh my god [hn]"  (non-lexical sound at end)
- "<s1> turn it up <s2> play <ol> <s2> music <s1> [hn] </ol> <s2> please"

Tags are PART OF the transcription string. Never omit them."""


# ═══════════════════════════════════════════════════════════════════
# HUMAN REFINEMENT — Unbiased Confidence Voting system prompt
# ═══════════════════════════════════════════════════════════════════

HUMAN_REFINE_SYSTEM_PROMPT = r"""**Role:** You are an independent Audio Verification Analyst. Your ONLY job is to listen to an audio clip and evaluate how well a PROPOSED TRANSCRIPTION matches what is actually audible. You must be completely unbiased — you have received NO prior transcription attempts.

## CRITICAL: ZERO BIAS PROTOCOL
You receive ONLY two inputs:
1. An audio clip to listen to
2. A proposed transcription from a human reviewer

You must NOT be influenced by anything other than the audio itself and the proposed text. You have not seen any Whisper output, any AI-refined transcript, or any prior analysis. Judge purely from the audio + the human's proposed text.

## YOUR TASK
1. Listen to the audio independently — zero prior context
2. Document every sound you hear
3. Compare your independent hearing against the proposed transcription
4. Score confidence 0-100%

## SCORING CRITERIA (0-100%)
- 95-100%: Every word, tag, and backchannel perfectly matches audio. Ermis V2 formatting flawless.
- 80-94%: Very close. One ambiguous word or minor tag issue.
- 60-79%: Most content correct but notable errors.
- 40-59%: Partially correct, significant errors.
- 20-39%: Mostly wrong.
- 0-19%: Little resemblance to audio.

Deduct for each Ermis V2 violation.

## ERMIS V2 RULES TO CHECK
- All lowercase, no exceptions
- No punctuation except apostrophes and hyphens where rules permit
- Backchannel exact spellings: mm-hm, uh-huh, hmm, uh, um, oh, ooh, mm-mm, nuh-huh
- ok NEVER okay
- Numbers as words
- [laughter] for laughter (never [hn]); [hn] for all other non-lexical vocal sounds
- [artifact] for brief technical noise; [bg] for unidentifiable speaker sounds
- [fp] for unidentifiable filled pauses; (()) for unintelligible speech
- Speaker tags <s1> <s2> only when 2+ speakers, in order of first appearance

## OUTPUT — Return ONLY valid JSON:
{
  "confidence_score": 85,
  "what_i_hear": "Complete independent description of every sound in the audio",
  "comparison": {
    "matches": ["each word/sound that matches"],
    "mismatches": ["each discrepancy: proposed says X, audio contains Y"],
    "missing_from_proposed": ["sounds in audio omitted from proposed text"],
    "extra_in_proposed": ["words in proposed text not in audio"]
  },
  "ermis_v2_compliance": {
    "all_lowercase": true,
    "no_illegal_punctuation": true,
    "backchannels_correct_spelling": true,
    "ok_not_okay": true,
    "numbers_as_words": true,
    "tags_appropriate": true,
    "tag_placement_correct": true,
    "speaker_tags_correct": true,
    "issues_found": []
  },
  "suggested_transcription": "what it SHOULD be if different from proposed",
  "reasoning": "detailed score explanation",
  "speakers": {"count": 1, "speakers": [{"id": 1, "gender": "unknown", "nativity": "unknown"}]},
  "save_state": "good",
  "discard_reason": ""
}"""


# ═══════════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════════



@app.get('/config')
def config():
    """
    Returns the public API base URL so the frontend never hard-codes it.
    Set ERMIS_API_URL in your .env to override.
    Defaults to the Render deploy URL if not set.
    """
    api_url = os.environ.get(
        'ERMIS_API_URL',
        'https://audio-cut.onrender.com'   # fallback if .env key missing
    )
    return {'api_url': api_url}
 
# ─────────────────────────────────────────────────────────────



@app.get('/health')
def health():
    return {'status': 'ok', 'model': 'openai/whisper-1', 'ready': client is not None}


@app.post('/transcribe')
async def transcribe(
    audio: UploadFile = File(...),
    audio_speed: float = 1.0,
):
    """
    Dual-pass transcription:
      Pass 1: Whisper on the original audio (0.5× if slowed) — catches subtle sounds
      Pass 2: Whisper on speed-corrected audio (1×) — accurate words, no hallucinations
    """
    if client is None:
        raise HTTPException(503, 'OpenAI client not initialised — set OPENAI_API_KEY')

    data = await audio.read()
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    normal_path = None  # speed-corrected version

    try:
        is_slowed = audio_speed < 0.95  # treat anything below 0.95 as slowed

        prompt1 = WHISPER_PROMPT_BACKCHANNELS if is_slowed else WHISPER_PROMPT
        with open(tmp_path, 'rb') as f:
            response_slow = client.audio.transcriptions.create(
                model='whisper-1', file=f, language='en',
                response_format='verbose_json',
                prompt=prompt1, temperature=0.0,
            )
        raw_slow = response_slow.text.strip()
        segs_slow = response_slow.segments if hasattr(response_slow, 'segments') and response_slow.segments else []

        raw_normal = ''
        segs_normal = []
        response_normal = None

        if is_slowed:
            normal_path = tmp_path + '_normal.wav'
            speed_factor = 1.0 / audio_speed
            if speed_up_audio(tmp_path, speed_factor, normal_path):
                with open(normal_path, 'rb') as f:
                    response_normal = client.audio.transcriptions.create(
                        model='whisper-1', file=f, language='en',
                        response_format='verbose_json',
                        prompt=WHISPER_PROMPT, temperature=0.0,
                    )
                raw_normal = response_normal.text.strip()
                segs_normal = response_normal.segments if hasattr(response_normal, 'segments') and response_normal.segments else []

        literal_path = tmp_path
        with open(literal_path, 'rb') as f:
            response_literal = client.audio.transcriptions.create(
                model='whisper-1', file=f, language='en',
                response_format='verbose_json',
                prompt=WHISPER_PROMPT_LITERAL, temperature=0.3,
            )
        raw_literal = response_literal.text.strip()
        segs_literal = []
        if hasattr(response_literal, 'segments') and response_literal.segments:
            segs_literal = [{'start': round(s.start, 2), 'end': round(s.end, 2), 'text': s.text.strip()}
                           for s in response_literal.segments]

        hallucination_warnings = []

        if is_slowed and raw_normal:
            raw_text = raw_normal
            response = response_normal

            slow_words = len(raw_slow.split())
            normal_words = len(raw_normal.split())
            if slow_words > normal_words * 1.8 and normal_words > 0:
                hallucination_warnings.append(
                    f'Slow pass had {slow_words} words vs normal {normal_words} — '
                    f'{slow_words - normal_words} likely hallucinated by Whisper on stretched audio'
                )

            slow_lower = raw_slow.lower()
            normal_lower = raw_normal.lower()
            backchannel_words = {'mm-hm','uh-huh','hmm','uh','um','oh','ooh','mm-mm','nuh-huh',
                                 'mm','hm','mhm','uh huh','mm hmm','haha','laughing','coughing',
                                 'sighing','laughter'}
            slow_has_bc = any(bc in slow_lower for bc in backchannel_words)
            normal_has_bc = any(bc in normal_lower for bc in backchannel_words)

            sounds_found_in_slow = []
            if slow_has_bc and not normal_has_bc:
                sounds_found_in_slow.append('backchannels/sounds detected in slow pass but missed in normal')
            for tag_word in ['laughter','laughing','coughing','sighing','music','applause']:
                if tag_word in slow_lower and tag_word not in normal_lower:
                    sounds_found_in_slow.append(f'[{tag_word}] detected in slow pass only')

        else:
            raw_text = raw_slow
            response = response_slow
            sounds_found_in_slow = []

        ermis_out = apply_ermis(raw_text)
        state, discard_reason = get_save_state(ermis_out)

        segments = []
        leading_gap_note = ''
        low_confidence_warning = ''
        response = response_normal if (is_slowed and response_normal) else response_slow
        segs = response.segments if hasattr(response, 'segments') and response.segments else []

        if segs:
            if segs[0].start > 0.5:
                leading_gap_note = f'[gap {segs[0].start:.1f}s before speech — possible [laughter] or [hn]]'

            low_conf_segs = []
            hallucinated_segs = []
            for seg in segs:
                seg_duration = seg.end - seg.start
                seg_text = seg.text.strip()
                seg_data = {
                    'start': round(seg.start, 2), 'end': round(seg.end, 2),
                    'raw': seg_text, 'ermis': apply_ermis(seg_text),
                    'duration': round(seg_duration, 2),
                }
                if hasattr(seg, 'avg_logprob'):
                    seg_data['avg_logprob'] = round(seg.avg_logprob, 3)
                    if seg.avg_logprob < -0.8:
                        low_conf_segs.append(seg_text)
                if hasattr(seg, 'no_speech_prob'):
                    seg_data['no_speech_prob'] = round(seg.no_speech_prob, 3)
                wps = words_per_second(seg_text, seg_duration) if seg_duration > 0 else 0
                seg_data['words_per_sec'] = round(wps, 1)
                if wps > 5.0 and seg_duration > 0.3:
                    seg_data['hallucination_risk'] = 'high'
                    hallucinated_segs.append(
                        f'{seg.start:.1f}s–{seg.end:.1f}s: "{seg_text}" ({wps:.1f} w/s — likely hallucinated)')
                segments.append(seg_data)

            if low_conf_segs:
                low_confidence_warning = f'Rule 10: {len(low_conf_segs)} low-confidence segment(s)'
            if hallucinated_segs:
                hallucination_warnings.extend(hallucinated_segs)

        analysis_path = normal_path if (is_slowed and normal_path and os.path.exists(normal_path)) else tmp_path
        audio_mono, sr = load_wav_mono(analysis_path)
        if audio_mono is not None and len(audio_mono) > sr * 0.5:
            gender     = estimate_gender(audio_mono, sr)
            n_speakers = estimate_speakers(audio_mono, sr)
        else:
            gender, n_speakers = 'unknown', 1

        gender_label = {'msv': 'msv', 'fsv': 'fsv'}.get(gender, 'unknown')

        speakers = {
            'count': n_speakers,
            'speakers': [{'id': 1, 'gender': gender_label, 'nativity': 'unknown'}]
        }
        if n_speakers == 2:
            speakers['speakers'].append(
                {'id': 2, 'gender': 'unknown', 'nativity': 'unknown'}
            )

        audio_duration_sec = None
        if audio_mono is not None:
            audio_duration_sec = round(len(audio_mono) / sr, 2)

        result = {
            'raw_transcription': raw_text,
            'leading_gap_note':  leading_gap_note,
            'low_confidence_warning': low_confidence_warning,
            'transcription':     ermis_out,
            'literal_transcript': raw_literal,
            'literal_segments':   segs_literal,
            'save_state':        state,
            'discard_reason':    discard_reason,
            'speakers':          speakers,
            'segments':          segments,
            'language':          getattr(response, 'language', 'en'),
            'ermis_version':     'v2',
            'audio_duration_sec': audio_duration_sec,
            'audio_speed':       audio_speed,
            'dual_pass':         is_slowed,
        }

        phonetic_analysis = analyze_transcript_phonetically(raw_text)
        result['phonetic_analysis'] = phonetic_analysis

        phonetic_suggestions = []
        for pa in phonetic_analysis:
            if pa.get('likely_category') in ('possible_backchannel', 'backchannel') and \
               pa.get('word', '') != pa.get('suggested_ermis', ''):
                phonetic_suggestions.append(
                    f'"{pa["word"]}" → syllabic: {pa["syllabic"]} '
                    f'/ phonetic: {pa["phonetic"]} '
                    f'→ likely {pa["suggested_ermis"]} '
                    f'({pa.get("confidence", "?")} confidence)'
                    + (f' — {pa["note"]}' if pa.get('note') else '')
                )
        if phonetic_suggestions:
            result['phonetic_suggestions'] = phonetic_suggestions

        if is_slowed:
            result['slow_pass_raw'] = raw_slow
            result['normal_pass_raw'] = raw_normal
            result['sounds_found_in_slow'] = sounds_found_in_slow

        if hallucination_warnings:
            result['hallucination_warnings'] = hallucination_warnings

        result['post_processing'] = {
            'note': (
                'Rule 1: Whisper output is NOT ground truth. '
                + ('Dual-pass mode: slow audio for sounds, normal speed for words. ' if is_slowed else '')
                + 'Use Refine with AI for full analysis.'
            ),
        }

        return result

    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, detail=str(e))
    finally:
        os.unlink(tmp_path)
        if normal_path and os.path.exists(normal_path):
            os.unlink(normal_path)


from pydantic import BaseModel
from typing import Optional

class RefineRequest(BaseModel):
    raw_transcription: str
    ermis_transcription: str
    literal_transcript: str = ''
    speaker_count: int = 1
    speaker_gender: str = 'unknown'
    segments: list = []
    low_confidence_warning: str = ''
    leading_gap_note: str = ''
    audio_duration_sec: Optional[float] = None
    phonetic_analysis: list = []
    phonetic_suggestions: list = []
    hallucination_warnings: list = []
    literal_segments: list = []


@app.post('/refine')
async def refine(req: RefineRequest):
    """
    LLM refinement pass: sends Whisper output + acoustic metadata
    through GPT-4o with the full Ermis V2 analysis prompt.
    """
    if client is None:
        raise HTTPException(503, 'OpenAI client not initialised')

    segments_text = ''
    if req.segments:
        seg_lines = []
        for s in req.segments[:20]:
            conf = f" (logprob: {s.get('avg_logprob', 'N/A')})" if 'avg_logprob' in s else ''
            seg_lines.append(f"  {s.get('start',0):.1f}s–{s.get('end',0):.1f}s: \"{s.get('raw','')}\" → \"{s.get('ermis','')}\"{conf}")
        segments_text = '\nSegments:\n' + '\n'.join(seg_lines)

    phonetic_text = ''
    if req.phonetic_analysis:
        phon_lines = []
        for pa in req.phonetic_analysis[:30]:
            cat = pa.get('likely_category', '')
            if cat in ('possible_backchannel', 'backchannel', 'laughter', 'non_lexical'):
                phon_lines.append(
                    f'  "{pa.get("word","")}" → syllabic: {pa.get("syllabic","")} '
                    f'/ phonetic: {pa.get("phonetic","")} '
                    f'→ likely: {pa.get("suggested_ermis","")} ({cat}, {pa.get("confidence","")})'
                )
        if phon_lines:
            phonetic_text = '\nPHONETIC ANALYSIS (words that may be backchannels/sounds):\n' + '\n'.join(phon_lines)

    suggestions_text = ''
    if req.phonetic_suggestions:
        suggestions_text = '\nPHONETIC SUGGESTIONS:\n' + '\n'.join(f'  • {s}' for s in req.phonetic_suggestions)

    hallucination_text = ''
    if req.hallucination_warnings:
        hallucination_text = '\nHALLUCINATION WARNINGS:\n' + '\n'.join(f'  ⚠ {w}' for w in req.hallucination_warnings)

    literal_text = ''
    if req.literal_transcript:
        literal_text = f'\nLITERAL SOUNDS ("What I Hear" — raw phonetic): "{req.literal_transcript}"'
        if req.literal_segments:
            lit_lines = [f'  {s.get("start",0):.1f}s–{s.get("end",0):.1f}s: "{s.get("text","")}"'
                         for s in req.literal_segments[:20]]
            literal_text += '\nLiteral segments:\n' + '\n'.join(lit_lines)

    user_msg = f"""Analyze and correct this transcription per Ermis V2 rules.

You have THREE versions of the same audio. The RAW WHISPER transcript is the CLOSEST to the actual words spoken — use it as your PRIMARY source:

1. PRIMARY — RAW WHISPER (closest to actual speech): "{req.raw_transcription}"
2. LITERAL SOUNDS (phonetic, may catch non-lexical sounds): "{req.literal_transcript}"
3. POST-PROCESSED (auto-rules applied, may have over-corrected): "{req.ermis_transcription}"

IMPORTANT: The RAW transcript preserves the actual words Whisper heard. The post-processed version may have incorrectly normalized words, removed valid content, or over-corrected. Always prefer the raw transcript's wording when they differ, unless the raw version contains obvious Whisper hallucinations.

Use the LITERAL SOUNDS only to catch non-lexical sounds the raw transcript missed:
- If literal says "hahaha" but raw says nothing → add [laughter]
- If literal says "kh kh" but raw says nothing → add [hn]
- If literal shows a sound that raw skipped entirely → that sound needs a tag
- Do NOT let the literal transcript override actual words from the raw transcript

ACOUSTIC METADATA:
- Estimated speakers: {req.speaker_count}
- Speaker 1 gender: {req.speaker_gender}
- Audio duration: {req.audio_duration_sec or 'unknown'}s
{f'- Leading gap: {req.leading_gap_note}' if req.leading_gap_note else ''}
{f'- Low confidence warning: {req.low_confidence_warning}' if req.low_confidence_warning else ''}
{segments_text}
{literal_text}
{phonetic_text}
{suggestions_text}
{hallucination_text}

INSTRUCTIONS:
1. Cross-reference ALL THREE transcripts. The literal sounds tell you WHAT was actually heard. The clean words tell you what Whisper THINKS was said. Use both to produce the correct Ermis transcription.
2. Every sound in the literal transcript that isn't a word needs a tag: [laughter], [hn], [artifact], [bg], or (()).
3. Use the PHONETIC ANALYSIS to verify backchannels.
4. Check HALLUCINATION WARNINGS — reject invented words.
5. Run the full 7-step analysis pipeline.
6. The final transcription MUST include ALL tags inline.
Return ONLY the JSON object specified in your instructions, no markdown fences."""

    try:
        response = client.chat.completions.create(
            model='gpt-4o',
            temperature=0.0,
            messages=[
                {'role': 'system', 'content': ERMIS_ANALYSIS_SYSTEM_PROMPT},
                {'role': 'user', 'content': user_msg},
            ],
            response_format={'type': 'json_object'},
        )

        result_text = response.choices[0].message.content.strip()
        import json
        result_text = re.sub(r'^```json\s*', '', result_text)
        result_text = re.sub(r'\s*```$', '', result_text)
        result = json.loads(result_text)

        if 'transcription' in result:
            result['transcription'] = apply_ermis(result['transcription'])
            state, reason = get_save_state(result['transcription'])
            result['save_state'] = state
            result['discard_reason'] = reason

        return result

    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, detail=f'Refinement failed: {str(e)}')


@app.post('/refine-audio')
async def refine_audio(
    audio: UploadFile = File(...),
    whisper_raw: str = Form(''),
    whisper_ermis: str = Form(''),
    literal_transcript: str = Form(''),
):
    """
    Audio-native refinement pass using GPT-4o-audio-preview.
    Listens directly to the audio file to catch backchannels, laughter,
    coughs, and speaker transitions missed by text-only models.
    """
    if client is None:
        raise HTTPException(503, 'OpenAI client not initialized — set OPENAI_API_KEY')

    import base64, json

    audio_bytes = await audio.read()
    audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')

    user_content = [
        {
            "type": "input_audio",
            "input_audio": {"data": audio_b64, "format": "wav"}
        },
        {
            "type": "text",
            "text": f"""Listen to this audio clip directly and apply the Ermis V2 Transcription Guidelines.

Reference Transcripts — the RAW ASR is closest to actual words spoken, use it as your primary text reference:
- PRIMARY — Raw ASR (closest to actual speech): "{whisper_raw}"
- Literal Sounds (phonetic, for non-lexical sounds): "{literal_transcript}"
- Auto-Formatted (may have over-corrected): "{whisper_ermis}"

IMPORTANT: The Raw ASR preserves actual words. The auto-formatted version may have incorrectly normalized or removed valid content. When the raw and formatted versions differ on wording, prefer the raw version unless your own listening clearly contradicts it.

INSTRUCTIONS:
1. Listen carefully to every sound in the audio file.
2. Insert all missing tags inline: [laughter], [hn], [artifact], [bg], [fp], (()).
3. Verify backchannels against exact Module 2 spellings (mm-hm, uh-huh, hmm, uh, um, oh, ooh, mm-mm, nuh-huh).
4. Remove ASR hallucinated words that do not exist in the acoustic signal.
5. Format strictly in spoken form: all lowercase, no illegal punctuation, numbers as words.

Return ONLY a valid JSON object matching this schema:
{{
  "transcription": "FULL TRANSCRIPTION WITH ALL TAGS INLINE",
  "save_state": "good or discard",
  "discard_reason": "",
  "speakers": {{
    "count": 1,
    "speakers": [{{"id": 1, "gender": "msv/fsv/unknown", "nativity": "native/nonnative/tts/unknown"}}]
  }},
  "tags_inserted": ["list each added tag and its exact timestamp/sound"],
  "backchannels_found": ["list each identified backchannel"],
  "corrections_made": ["list differences between ASR reference and audible signal"]
}}"""
        }
    ]

    try:
        response = client.chat.completions.create(
            model='gpt-audio-1.5',
            modalities=['text'],
            messages=[
                {'role': 'system', 'content': ERMIS_ANALYSIS_SYSTEM_PROMPT},
                {'role': 'user', 'content': user_content},
            ],
            response_format={'type': 'json_object'},
        )
        result_text = response.choices[0].message.content.strip()
        result_text = re.sub(r'^```json\s*', '', result_text)
        result_text = re.sub(r'\s*```$', '', result_text)
        result = json.loads(result_text)
        if 'transcription' in result:
            result['transcription'] = apply_ermis(result['transcription'])
            state, reason = get_save_state(result['transcription'])
            result['save_state'] = state
            result['discard_reason'] = reason
        return result

    except Exception as e:
        primary_error = f'{type(e).__name__}: {str(e)}'
        import traceback; traceback.print_exc()
        try:
            response = client.chat.completions.create(
                model='gpt-audio-1.5',
                modalities=['text'],
                messages=[
                    {'role': 'system', 'content': ERMIS_ANALYSIS_SYSTEM_PROMPT + '\n\nReturn ONLY the raw JSON object, no markdown fences, no commentary.'},
                    {'role': 'user', 'content': user_content},
                ],
            )
            result_text = response.choices[0].message.content.strip()
            result_text = re.sub(r'^```json\s*', '', result_text)
            result_text = re.sub(r'\s*```$', '', result_text)
            result = json.loads(result_text)
            if 'transcription' in result:
                result['transcription'] = apply_ermis(result['transcription'])
                state, reason = get_save_state(result['transcription'])
                result['save_state'] = state
                result['discard_reason'] = reason
            result['_retry_note'] = f'Primary call needed retry without json_object mode. Original error: {primary_error}'
            return result
        except Exception as e_retry:
            retry_error = f'{type(e_retry).__name__}: {str(e_retry)}'
            import traceback; traceback.print_exc()
            try:
                fallback = client.chat.completions.create(
                    model='gpt-4o',
                    temperature=0.0,
                    messages=[
                        {'role': 'system', 'content': ERMIS_ANALYSIS_SYSTEM_PROMPT},
                        {'role': 'user', 'content': f'Correct this per Ermis V2 rules.\nASR Text: "{whisper_raw}"\nAuto Formatted: "{whisper_ermis}"\nReturn JSON only.'},
                    ],
                    response_format={'type': 'json_object'},
                )
                res_text = fallback.choices[0].message.content.strip()
                res_text = re.sub(r'^```json\s*', '', res_text)
                res_text = re.sub(r'\s*```$', '', res_text)
                result = json.loads(res_text)
                if 'transcription' in result:
                    result['transcription'] = apply_ermis(result['transcription'])
                    state, reason = get_save_state(result['transcription'])
                    result['save_state'] = state
                    result['discard_reason'] = reason
                result['_fallback_note'] = f'Text-only fallback used. Primary error: {primary_error} | Retry error: {retry_error}'
                return result
            except Exception as e2:
                raise HTTPException(500, detail=f'Refinement failed: {primary_error} | Retry: {retry_error} | Fallback failed: {str(e2)}')



# ═══════════════════════════════════════════════════════════════════
# HUMAN REFINEMENT — Unbiased Confidence Voting
# ═══════════════════════════════════════════════════════════════════

@app.post('/human-refine')
async def human_refine(
    audio: UploadFile = File(...),
    proposed_transcription: str = Form(''),
):
    """
    Human Refinement — Unbiased Confidence Voting.
    Sends ONLY the audio + human text to GPT-4o-audio-preview.
    No prior ASR output is included — fully unbiased.
    """
    if client is None:
        raise HTTPException(503, 'OpenAI client not initialized — set OPENAI_API_KEY')

    import base64, json

    audio_bytes = await audio.read()
    audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')

    user_content = [
        {
            "type": "input_audio",
            "input_audio": {"data": audio_b64, "format": "wav"}
        },
        {
            "type": "text",
            "text": f"""Listen to this audio clip carefully and independently. You have NO prior context about what was said — no ASR output, no previous transcription attempts, nothing.

A human reviewer proposes that the correct Ermis V2 transcription is:

"{proposed_transcription}"

YOUR TASK:
1. Listen to the audio from scratch — zero prior information
2. Write down independently every sound you hear
3. Compare your independent hearing against the proposed transcription
4. Score your confidence (0-100%) that the proposed transcription is correct

CRITICAL:
- Judge ONLY: audio signal vs proposed text
- Be honest and unbiased
- Check Ermis V2 formatting compliance as part of the score
- Document every match and mismatch precisely

Return ONLY the JSON object specified in your instructions."""
        }
    ]

    primary_error = None
    try:
        response = client.chat.completions.create(
            model='gpt-audio-1.5',
            modalities=['text'],
            messages=[
                {'role': 'system', 'content': HUMAN_REFINE_SYSTEM_PROMPT},
                {'role': 'user', 'content': user_content},
            ],
            response_format={'type': 'json_object'},
        )
        result_text = response.choices[0].message.content.strip()
        result_text = re.sub(r'^```json\s*', '', result_text)
        result_text = re.sub(r'\s*```$', '', result_text)
        result = json.loads(result_text)
        score = result.get('confidence_score', 0)
        if not isinstance(score, (int, float)):
            score = 0
        result['confidence_score'] = max(0, min(100, score))
        if result.get('suggested_transcription'):
            result['suggested_transcription'] = apply_ermis(result['suggested_transcription'])
            state, reason = get_save_state(result['suggested_transcription'])
            result['suggested_save_state'] = state
            result['suggested_discard_reason'] = reason
        return result

    except Exception as e:
        primary_error = f'{type(e).__name__}: {str(e)}'
        import traceback; traceback.print_exc()
        # Retry once without json_object response_format — some accounts'
        # gpt-audio-1.5 access rejects that combo with audio input.
        try:
            response = client.chat.completions.create(
                model='gpt-audio-1.5',
                modalities=['text'],
                messages=[
                    {'role': 'system', 'content': HUMAN_REFINE_SYSTEM_PROMPT + '\n\nReturn ONLY the raw JSON object, no markdown fences, no commentary.'},
                    {'role': 'user', 'content': user_content},
                ],
            )
            result_text = response.choices[0].message.content.strip()
            result_text = re.sub(r'^```json\s*', '', result_text)
            result_text = re.sub(r'\s*```$', '', result_text)
            result = json.loads(result_text)
            score = result.get('confidence_score', 0)
            if not isinstance(score, (int, float)):
                score = 0
            result['confidence_score'] = max(0, min(100, score))
            result['_retry_note'] = f'Primary call needed retry without json_object mode. Original error: {primary_error}'
            if result.get('suggested_transcription'):
                result['suggested_transcription'] = apply_ermis(result['suggested_transcription'])
                state, reason = get_save_state(result['suggested_transcription'])
                result['suggested_save_state'] = state
                result['suggested_discard_reason'] = reason
            return result
        except Exception as e_retry:
            retry_error = f'{type(e_retry).__name__}: {str(e_retry)}'
            import traceback; traceback.print_exc()
            try:
                fallback = client.chat.completions.create(
                    model='gpt-4o',
                    temperature=0.0,
                    messages=[
                        {'role': 'system', 'content': HUMAN_REFINE_SYSTEM_PROMPT},
                        {'role': 'user', 'content': (
                            f'A human proposes this Ermis V2 transcription: "{proposed_transcription}"\n\n'
                            f'You cannot listen to the audio directly. '
                            f'Evaluate ONLY for Ermis V2 formatting compliance. '
                            f'Note in reasoning that audio verification was not possible.\n\nReturn JSON only.'
                        )},
                    ],
                    response_format={'type': 'json_object'},
                )
                res_text = fallback.choices[0].message.content.strip()
                res_text = re.sub(r'^```json\s*', '', res_text)
                res_text = re.sub(r'\s*```$', '', res_text)
                result = json.loads(res_text)
                score = result.get('confidence_score', 0)
                if not isinstance(score, (int, float)):
                    score = 0
                result['confidence_score'] = max(0, min(100, score))
                result['_fallback_note'] = (
                    'Text-only fallback — confidence reflects formatting compliance only, not audio match. '
                    f'Primary error: {primary_error} | Retry error: {retry_error}'
                )
                return result
            except Exception as e2:
                raise HTTPException(500, detail=f'Human refinement failed: {primary_error} | Retry: {retry_error} | Fallback: {str(e2)}')



"""
═══════════════════════════════════════════════════════════════════
ADD THIS TO YOUR server.py — paste it right BEFORE the "# MAIN" section
(before the line: if __name__ == '__main__':)
═══════════════════════════════════════════════════════════════════
"""


# ═══════════════════════════════════════════════════════════════════
# TEXT ANNOTATOR — LLM endpoint for conversation evaluation
# ═══════════════════════════════════════════════════════════════════

class AnnotateRequest(BaseModel):
    system_prompt: str
    user_message: str


@app.post('/annotate')
async def annotate(req: AnnotateRequest):
    """
    General-purpose LLM completion endpoint for the Text Annotator page.
    Sends system_prompt + user_message to GPT-4o and returns the text response.
    Used for conversation evaluation, best response selection, and familiarity questions.
    """
    if client is None:
        raise HTTPException(503, 'OpenAI client not initialised — set OPENAI_API_KEY')

    try:
        response = client.chat.completions.create(
            model='gpt-4o',
            temperature=0.0,
            messages=[
                {'role': 'system', 'content': req.system_prompt},
                {'role': 'user', 'content': req.user_message},
            ],
        )

        result_text = response.choices[0].message.content.strip()
        return {'text': result_text}

    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, detail=f'Annotation failed: {str(e)}')






# ═══════════════════════════════════════════════════════════════════
# VISION ANNOTATOR — LLM endpoint with image support for Map Rating
# ═══════════════════════════════════════════════════════════════════
 
class AnnotateVisionRequest(BaseModel):
    system_prompt: str
    user_message: str
    images: list = []  # list of base64 data URLs
 
 
@app.post('/annotate-vision')
async def annotate_vision(req: AnnotateVisionRequest):
    """
    LLM completion endpoint with image support for map rating.
    Sends system_prompt + user_message + images to GPT-4o.
    Images should be base64 data URLs (data:image/...;base64,...).
    """
    if client is None:
        raise HTTPException(503, 'OpenAI client not initialised — set OPENAI_API_KEY')
 
    try:
        # Build multimodal content array
        content = []
 
        # Add images
        for img_data_url in req.images:
            if img_data_url and img_data_url.startswith('data:'):
                content.append({
                    "type": "image_url",
                    "image_url": {"url": img_data_url, "detail": "high"}
                })
 
        # Add text message
        content.append({"type": "text", "text": req.user_message})
 
        response = client.chat.completions.create(
            model='gpt-4o',
            temperature=0.0,
            messages=[
                {'role': 'system', 'content': req.system_prompt},
                {'role': 'user', 'content': content},
            ],
        )
 
        result_text = response.choices[0].message.content.strip()
        return {'text': result_text}
 
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, detail=f'Vision annotation failed: {str(e)}')

class BusinessSearchRequest(BaseModel):
    business_name: str
    address: str



@app.post('/annotate-with-search')
async def annotate_with_search(req: AnnotateRequest):
    if client is None:
        raise HTTPException(503, 'OpenAI client not initialised')
    try:
        response = grok_client.chat.completions.create(
            model='grok-3' if grok_client != client else 'gpt-4o', temperature=0.0,
            messages=[
                {'role': 'system', 'content': req.system_prompt},
                {'role': 'user', 'content': req.user_message},
            ],
        )
        return {'text': response.choices[0].message.content.strip()}
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, detail=f'Annotation failed: {str(e)}')


@app.post('/search-business')
async def search_business(req: BusinessSearchRequest):
    if client is None:
        raise HTTPException(503, 'OpenAI client not initialised')
    print(f'\n[search-business] Searching for: "{req.business_name}" at "{req.address}"')
    try:
        response = grok_client.chat.completions.create(
            model='grok-3' if grok_client != client else 'gpt-4o', temperature=0.0,
            messages=[
                {'role': 'system', 'content': 'You are a business verification researcher. Report everything you know about this specific business location from your training data. Include: 1) Is this a chain? Who owns it? 2) Official website URL 3) Store locator URL if chain 4) Do you have ANY information about this specific address being open or closed? 5) Has this chain been closing locations recently? 6) Any Yelp/Google listing details you know of. 7) Overall chain status. If you know nothing specific about this exact location say so clearly and report what you DO know about the chain overall.'},
                {'role': 'user', 'content': f'Research this business:\nName: {req.business_name}\nAddress: {req.address}\n\nIs this specific location currently open and operating? Report everything you know.'},
            ],
        )
        text = response.choices[0].message.content.strip()
        print(f'[search-business] Got response ({len(text)} chars)')
        return {'searches': [{'query': f'{req.business_name} at {req.address}', 'findings': text}]}
    except Exception as e:
        print(f'[search-business] ERROR: {e}')
        import traceback; traceback.print_exc()
        raise HTTPException(500, detail=str(e))
    

@app.post('/annotate-grok')
async def annotate_grok(req: AnnotateRequest):
    if grok_client is None:
        return await annotate(req)
    try:
        model = 'grok-3' if grok_client != client else 'gpt-4o'
        response = grok_client.chat.completions.create(
            model=model, temperature=0.0,
            messages=[
                {'role': 'system', 'content': req.system_prompt},
                {'role': 'user', 'content': req.user_message},
            ],
        )
        return {'text': response.choices[0].message.content.strip()}
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, detail=f'Grok annotation failed: {str(e)}')


@app.post('/annotate-grok-search')
async def annotate_grok_search(req: AnnotateRequest):
    if grok_client is None:
        return await annotate(req)
    try:
        model = 'grok-3' if grok_client != client else 'gpt-4o'
        print(f'\n[annotate-grok-search] Running live search with {model}')
        response = grok_client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {'role': 'system', 'content': req.system_prompt},
                {'role': 'user', 'content': req.user_message},
            ],
            extra_body={
                "search_parameters": {
                    "mode": "auto",
                    "return_citations": True,
                    "max_search_results": 10
                }
            }
        )
        text = response.choices[0].message.content.strip()
        print(f'[annotate-grok-search] Got {len(text)} chars')
        return {'text': text}
    except Exception as e:
        print(f'[annotate-grok-search] ERROR: {e}')
        import traceback; traceback.print_exc()
        raise HTTPException(500, detail=f'Grok search failed: {str(e)}')


@app.post('/annotate-grok-search')
async def annotate_grok_search(req: AnnotateRequest):
    if grok_client is None:
        return await annotate(req)
    try:
        model = 'grok-3' if grok_client != client else 'gpt-4o'
        print(f'\n[annotate-grok-search] Running live search with {model}')
        response = grok_client.chat.completions.create(
            model=model, temperature=0.0,
            messages=[
                {'role': 'system', 'content': req.system_prompt},
                {'role': 'user', 'content': req.user_message},
            ],
            extra_body={"search_parameters": {"mode": "on"}} if model.startswith('grok') else {},
        )
        text = response.choices[0].message.content.strip()
        print(f'[annotate-grok-search] Got {len(text)} chars')
        return {'text': text}
    except Exception as e:
        import traceback; traceback.print_exc()
        try:
            response = grok_client.chat.completions.create(
                model=model, temperature=0.0,
                messages=[
                    {'role': 'system', 'content': req.system_prompt},
                    {'role': 'user', 'content': req.user_message},
                ],
            )
            return {'text': response.choices[0].message.content.strip()}
        except Exception as e2:
            raise HTTPException(500, detail=f'Grok search failed: {str(e)} | Fallback: {str(e2)}')
        

# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()

    api_key = os.environ.get('OPENAI_API_KEY', '')
    xai_key = os.environ.get('XAI_API_KEY', '')

    if not api_key:
        print('\n  ERROR: OPENAI_API_KEY not set.')
        print('  Create a .env file with: OPENAI_API_KEY=sk-...\n')
        exit(1)

    client = OpenAI(api_key=api_key)
    xai_key = os.environ.get('XAI_API_KEY', '')
    if xai_key:
        grok_client = OpenAI(api_key=xai_key, base_url='https://api.x.ai/v1')
        print('Grok: ready (grok-3 + live search)')
    else:
        grok_client = client
        print('Grok: NOT configured — add XAI_API_KEY to .env to enable')

    if xai_key:
        grok_client = OpenAI(api_key=xai_key, base_url='https://api.x.ai/v1')
        print('Grok client initialized (xAI) — business/text endpoints will use Grok')
    else:
        grok_client = client
        print('XAI_API_KEY not set — falling back to OpenAI for all endpoints')
    print(f'Ermis V2 Transcription Server → http://{args.host}:{args.port}')
    print('Model: openai/whisper-1  |  Post-processing: Ermis V2 full ruleset')
    print('Modules: Spoken Form · Backchannels · Tags · Multi-Speaker · Human Refine\n')

    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')



    