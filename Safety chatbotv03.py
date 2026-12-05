"""Safety Instruction Chatbot — HSE assistant (v03, improved).

Answers health & safety questions from an Excel knowledge base and plays the
matching safety video. Single-file Streamlit app, entry point unchanged:
"Safety chatbotv03.py".

It reads the bundled "Safety chatbot.xlsx" from the repo automatically, so the
app works the moment it is opened. An operator can still upload a different
.xlsx from the sidebar.

Only libraries that are already in requirements.txt are used:
streamlit, pandas, numpy, scikit-learn, openpyxl, sentence-transformers.
"""

from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import streamlit as st

try:  # scikit-learn is in requirements.txt; the app still runs without it
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    _HAS_SKLEARN = True
except Exception:  # pragma: no cover
    _HAS_SKLEARN = False

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
APP_TITLE = "🛡️ Safety Instruction Chatbot"
KB_FILENAME = "Safety chatbot.xlsx"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
REQUIRED_COLUMNS = ("question", "answer", "topic", "video_url")

MIN_SCORE = 0.25       # with embeddings: below this we show close matches only
SURE_SCORE = 0.50      # with embeddings: above this we do not push alternatives
MIN_SCORE_LEX = 0.25   # same, when only word matching is available
SURE_SCORE_LEX = 0.60
MAX_SUGGESTIONS = 3


# ============================================================================
# Core logic (no Streamlit calls) — kept separate so it can be tested alone
# ============================================================================
_ARABIC_RANGE = re.compile(r"[\u0600-\u06FF]")
_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_NON_WORD = re.compile(r"[^\w\s\u0600-\u06FF]+", re.UNICODE)
_SPACES = re.compile(r"\s+")

_AR_NORMALISE = str.maketrans(
    {
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
        "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه",
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    }
)

_ACRONYMS = {"ppe": "PPE", "cpr": "CPR", "hse": "HSE", "osha": "OSHA", "sds": "SDS"}

# Words that carry no meaning for matching (English and Egyptian/Arabic).
_EN_STOPWORDS = {
    "what", "whats", "is", "are", "am", "how", "to", "do", "does", "did", "i",
    "the", "a", "an", "of", "for", "in", "on", "at", "my", "me", "we", "us",
    "you", "your", "it", "its", "this", "that", "these", "those", "and", "or",
    "be", "been", "can", "should", "must", "when", "where", "why", "which",
    "with", "from", "by", "not", "no", "there", "here", "was", "were", "will",
    "would", "could", "about", "tell", "explain", "please", "some", "any", "have",
    "has", "had", "if", "then", "so", "also",
}
_AR_STOPWORDS = {
    "من", "في", "على", "علي", "عن", "الى", "الي", "هو", "هي", "هل", "ما", "ماذا",
    "كيف", "لماذا", "متى", "اين", "هذا", "هزه", "ذلك", "تلك", "التي", "الذي", "و",
    "او", "ثم", "مع", "كان", "كانت", "لا", "نعم", "ان", "انا", "انت", "ده", "دى",
    "ايه", "ازاي", "اكون", "يكون", "عندي", "عند", "لي", "لك", "به", "بها", "كل",
    "اي", "بعض", "لو", "فيها", "فيه",
}
STOPWORDS = _EN_STOPWORDS | _AR_STOPWORDS


def has_arabic(text: str) -> bool:
    """True when the text contains Arabic letters."""
    return bool(_ARABIC_RANGE.search(str(text or "")))


def normalize(text: str) -> str:
    """Lower-case, strip Arabic diacritics and unify letter shapes.

    Used for word matching only; the text shown to the user is never changed.
    """
    t = unicodedata.normalize("NFKC", str(text or "")).lower()
    t = _ARABIC_DIACRITICS.sub("", t).replace("\u0640", "")  # diacritics, tatweel
    t = t.translate(_AR_NORMALISE)
    t = _NON_WORD.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


def clean_cell(value) -> str:
    """Turn an Excel cell into clean display text."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return ""
    # The sheet stores line breaks as the two characters \ and n.
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    return text.strip()


def pretty_topic(topic: str) -> str:
    """'ppe training' -> 'PPE Training'; Arabic topics are left untouched."""
    topic = clean_cell(topic)
    if not topic:
        return ""
    if has_arabic(topic):
        return topic
    words = []
    for word in topic.split():
        words.append(_ACRONYMS.get(word.lower(), word.capitalize()))
    return " ".join(words)


def keywords(text: str) -> str:
    """Meaningful words only, so a shared filler word cannot fake a match."""
    return " ".join(w for w in normalize(text).split() if w not in STOPWORDS)


def is_web_url(url: str) -> bool:
    """Only http(s) links are handed to the video player."""
    return bool(re.match(r"^https?://[^\s]+\.[^\s]+", str(url or "").strip(), re.IGNORECASE))


def answer_to_html(text: str) -> str:
    """Plain text -> simple HTML (bold, line breaks, bullets) for RTL rendering."""
    import html as _html

    def inline(chunk: str) -> str:
        escaped = _html.escape(chunk, quote=False)
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
        return re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", escaped)

    lines = []
    for raw in str(text).split("\n"):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("- ", "• ", "* ")):
            lines.append("• " + inline(line[2:].strip()))
        else:
            lines.append(inline(line))
    return "<br>".join(lines)



def lexical_scores(query: str, lex_index, size: int) -> np.ndarray:
    """Word overlap first, letter overlap as a tie-breaker. Works in both languages."""
    if not _HAS_SKLEARN or lex_index is None:
        return np.zeros(max(size, 1), dtype=float)
    try:
        word = cosine_similarity(
            lex_index["word_vectorizer"].transform([keywords(query) or " "]),
            lex_index["word_matrix"],
        )[0]
        char = cosine_similarity(
            lex_index["char_vectorizer"].transform([normalize(query) or " "]),
            lex_index["char_matrix"],
        )[0]
        return 0.75 * word + 0.25 * char
    except Exception:
        return np.zeros(max(size, 1), dtype=float)


def build_scores(query: str, lex_index, embeddings) -> tuple[np.ndarray, bool]:
    """Return one score per knowledge-base row, and whether embeddings were used."""
    size = int(embeddings.shape[0]) if embeddings is not None else 0
    lex = lexical_scores(query, lex_index, size)

    emb = None
    if embeddings is not None:
        try:
            model, _err = load_model()
            if model is not None:
                vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
                emb = np.clip(np.asarray(embeddings @ vec.T).ravel(), 0.0, 1.0)
        except Exception:
            emb = None

    if emb is not None and emb.any():
        return 0.7 * emb + 0.3 * lex[: len(emb)], True
    return lex[: max(size, len(lex))], False


# ---------------------------- cached resources ------------------------------
@st.cache_data(show_spinner=False)
def load_knowledge_base(raw: bytes, name: str) -> tuple[pd.DataFrame, str]:
    """Read and clean the Excel knowledge base. Cached per file content."""
    df = pd.read_excel(io.BytesIO(raw))
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("missing columns: " + ", ".join(missing))

    for column in REQUIRED_COLUMNS:
        df[column] = df[column].map(clean_cell)

    df = df[(df["question"] != "") & (df["answer"] != "")].copy()
    df["topic"] = df["topic"].where(df["topic"] != "", "General")
    df = df.drop_duplicates(subset=["question"]).reset_index(drop=True)
    return df, name


@st.cache_data(show_spinner=False)
def build_lexical_index(questions: tuple[str, ...]):
    """Word and letter n-gram index; works for Arabic and English without a model."""
    if not _HAS_SKLEARN or not questions:
        return None
    word_vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    word_matrix = word_vectorizer.fit_transform([keywords(q) or " " for q in questions])
    char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    char_matrix = char_vectorizer.fit_transform([normalize(q) or " " for q in questions])
    return {
        "word_vectorizer": word_vectorizer,
        "word_matrix": word_matrix,
        "char_vectorizer": char_vectorizer,
        "char_matrix": char_matrix,
    }


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the sentence-embedding model once. Returns (model, error)."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(MODEL_NAME), ""
    except Exception as exc:  # no internet, memory, torch problem, ...
        return None, str(exc)[:200]


@st.cache_data(show_spinner=False)
def embed_questions(questions: tuple[str, ...]):
    """Embed the knowledge-base questions once, not on every rerun."""
    model, _err = load_model()
    if model is None or not questions:
        return None
    try:
        vectors = model.encode(list(questions), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")
    except Exception:
        return None


def prepare_kb(df: pd.DataFrame):
    """All derived data for one knowledge base: index, embeddings, topics."""
    questions = tuple(df["question"].tolist())
    lex_index = build_lexical_index(questions)
    embeddings = embed_questions(questions)
    topics: dict[str, list[int]] = {}
    for idx, topic in enumerate(df["topic"].tolist()):
        topics.setdefault(pretty_topic(topic) or "General", []).append(idx)
    return {"questions": questions, "lex": lex_index, "emb": embeddings, "topics": topics}


# ============================================================================
# UI starts here
# ============================================================================
st.set_page_config(page_title="Safety Chatbot", page_icon="🛡️", layout="centered")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 5.5rem; max-width: 780px;}
      h1 {font-size: 1.65rem !important; line-height: 1.3 !important;}
      [data-testid="stChatMessage"] {border-radius: 14px;}
      .kb-note {font-size: 0.82rem; opacity: 0.7; margin-bottom: 0.15rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------- text strings -------------------------------
T = {
    "ar": {
        "topic_head": "**الموضوع:** {topic}",
        "match": "درجة التشابه <span dir='ltr'>{pct}</span>",
        "closest_match": "أقرب مطابقة عندي <span dir='ltr'>{pct}</span>",
        "no_match": (
            "مش لاقي إجابة مناسبة للسؤال ده في قاعدة المعرفة.\n\n"
            "جرّب تصيغ السؤال بكلمات أبسط، أو اختار من المواضيع اللي تحت."
        ),
        "no_video": "لا يوجد فيديو مسجّل للموضوع ده.",
        "menu": "المواضيع المتاحة:",
        "contact": (
            "لو محتاج مساعدة فورية، تواصل مع مسؤول السلامة في موقعك، "
            "أو راسلني على engineer_mohamedibrahim@hotmail.com"
        ),
        "search": "🔎 ابحث على جوجل",
    },
    "en": {
        "topic_head": "**Topic:** {topic}",
        "match": "Match {pct}",
        "closest_match": "Closest match I have, {pct}",
        "no_match": (
            "I could not find a good answer to that in the knowledge base.\n\n"
            "Try simpler wording, or pick one of the topics below."
        ),
        "no_video": "No video recorded for this topic.",
        "menu": "Available topics:",
        "contact": (
            "For urgent help, contact the safety officer at your site, "
            "or email engineer_mohamedibrahim@hotmail.com"
        ),
        "search": "🔎 Search on Google",
    },
}


def t(lang: str, key: str) -> str:
    return T[lang][key]


def queue_question(text: str) -> None:
    """Send a question from a button as if the visitor had typed it."""
    st.session_state.pending = text


# ------------------------------ knowledge base ------------------------------
def repo_kb_path() -> Path:
    try:
        return Path(__file__).resolve().with_name(KB_FILENAME)
    except Exception:  # pragma: no cover
        return Path(KB_FILENAME)


def read_bundled_kb() -> bytes | None:
    path = repo_kb_path()
    try:
        if path.is_file():
            return path.read_bytes()
    except Exception:
        pass
    return None


with st.sidebar:
    st.header("⚙️ Settings · الإعدادات")
    uploaded = st.file_uploader(
        "Upload a different Excel · ارفع ملف Excel تاني",
        type=["xlsx"],
        help="Columns: question, answer, topic, video_url",
    )
    if st.button("🗑️ New chat · محادثة جديدة", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pop("pending", None)
        st.rerun()

# The uploaded file wins; otherwise the Excel that ships with the app is used.
raw_bytes: bytes | None = None
kb_name = ""
if uploaded is not None:
    raw_bytes, kb_name = uploaded.getvalue(), uploaded.name
else:
    raw_bytes, kb_name = read_bundled_kb(), KB_FILENAME

kb_df: pd.DataFrame | None = None
kb_error = ""
if raw_bytes:
    try:
        kb_df, kb_name = load_knowledge_base(raw_bytes, kb_name)
    except ValueError as exc:
        kb_error = (
            f"The file is missing required columns ({exc}). "
            "It needs: question, answer, topic, video_url."
        )
    except Exception:
        kb_error = "Could not read that file as a valid .xlsx. · مش قادر أقرأ الملف ده."
    if kb_df is not None and kb_df.empty:
        kb_error = "The file has no usable rows. · الملف مفيهوش صفوف صالحة."

kb = prepare_kb(kb_df) if kb_df is not None and not kb_df.empty else None

with st.sidebar:
    if kb:
        st.subheader("Topics · المواضيع")
        for topic, rows in kb["topics"].items():
            st.button(
                topic,
                key=f"topic::{topic}",
                on_click=queue_question,
                args=(kb["questions"][rows[0]],),
                use_container_width=True,
            )
    with st.expander("ℹ️ How it works · إزاي بيشتغل"):
        st.markdown(
            "Your question is matched to the closest entry in the Excel "
            "knowledge base (question, answer, topic, video_url), and the "
            "answer is shown with its video.\n\n"
            "التطبيق بيطابق سؤالك مع أقرب سؤال في ملف الإكسل، ويعرض الإجابة "
            "والفيديو الخاص بيها."
        )
    st.markdown("---")
    st.caption("Demo by **Mohamed Ibrahim**")
    st.link_button(
        "✉️ Email me · راسلني",
        "mailto:engineer_mohamedibrahim@hotmail.com",
        use_container_width=True,
    )

# --------------------------------- header -----------------------------------
st.title(APP_TITLE)
if kb:
    st.markdown(
        f"<div dir='rtl' class='kb-note'>مساعد السلامة والصحة المهنية · "
        f"{len(kb_df)} أسئلة · {len(kb['topics'])} مواضيع</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='kb-note'>Health &amp; Safety assistant · "
        f"{len(kb_df)} entries · {len(kb['topics'])} topics</div>",
        unsafe_allow_html=True,
    )

# ------------------------------ chat history --------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        content = message.get("content", "")
        lang = message.get("lang") or ("ar" if has_arabic(content) else "en")

        if message.get("html"):
            st.markdown(content, unsafe_allow_html=True)
        elif message["role"] == "assistant" and has_arabic(content):
            st.markdown(
                f"<div dir='rtl' style='text-align:right'>{answer_to_html(content)}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(content)

        caption = message.get("caption")
        if caption:
            if has_arabic(caption):
                st.markdown(
                    f"<div dir='rtl' class='kb-note' style='text-align:right'>{caption}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption(caption)

        for label, url in message.get("links", []):
            st.link_button(label, url)

        video = message.get("video") or ""
        if video:
            try:
                st.video(video)
            except Exception:
                st.caption(t(lang, "no_video"))
            st.markdown(f"[▶️ YouTube]({video})")

        for suggestion in message.get("suggestions", []):
            st.button(
                suggestion,
                key=f"sg::{message.get('id')}::{suggestion}",
                on_click=queue_question,
                args=(suggestion,),
            )


# ------------------------------- answer logic -------------------------------
def answer_question(question: str) -> dict:
    lang = "ar" if has_arabic(question) else "en"
    question = question.strip()
    low = normalize(question)

    if low in {"menu", "list", "topics", "help", "قائمه", "القائمه", "المواضيع"}:
        lines = "\n".join(f"- {topic}" for topic in kb["topics"])
        return {"role": "assistant", "lang": lang, "content": f"{t(lang, 'menu')}\n\n{lines}"}

    scores, used_embeddings = build_scores(question, kb["lex"], kb["emb"])
    order = np.argsort(scores)[::-1]
    best_idx = int(order[0])
    best_score = float(scores[best_idx])
    min_score = MIN_SCORE if used_embeddings else MIN_SCORE_LEX
    sure_score = SURE_SCORE if used_embeddings else SURE_SCORE_LEX

    if best_score < min_score:
        search_url = "https://www.google.com/search?q=" + quote_plus(question)
        return {
            "role": "assistant",
            "lang": lang,
            "content": f"{t(lang, 'no_match')}\n\n{t(lang, 'contact')}",
            "links": [(t(lang, "search"), search_url)],
            "suggestions": [kb["questions"][i] for i in order[:MAX_SUGGESTIONS]],
        }

    row = kb_df.iloc[best_idx]
    topic = pretty_topic(row["topic"])
    heading = t(lang, "topic_head").format(topic=topic) if topic else ""
    content = f"{heading}\n\n{row['answer']}" if heading else row["answer"]

    caption = t(lang, "match").format(pct=f"{best_score:.0%}")
    suggestions: list[str] = []
    if best_score < sure_score:
        caption = t(lang, "closest_match").format(pct=f"{best_score:.0%}")
        others = [int(i) for i in order[1:] if scores[i] >= min_score][:2]
        suggestions = [kb["questions"][i] for i in others]

    video = row["video_url"]
    return {
        "role": "assistant",
        "lang": lang,
        "content": content,
        "caption": caption,
        "video": video if is_web_url(video) else "",
        "suggestions": suggestions,
    }


# --------------------------------- chat UI ----------------------------------
if kb is None:
    st.warning(kb_error or "No knowledge base is available. · مفيش قاعدة معرفة متاحة.")
    st.info(
        "Upload an Excel file from the sidebar, or make sure "
        f"`{KB_FILENAME}` sits next to the app file in the repo.\n\n"
        "ارفع ملف Excel من القائمة الجانبية، أو تأكد إن ملف "
        f"`{KB_FILENAME}` موجود جنب ملف التطبيق في الريبو."
    )
    st.stop()

if not st.session_state.messages:
    welcome_ar = (
        "👋 أهلاً بك في مساعد السلامة والصحة المهنية.\n\n"
        "اسأل عن أي إجراء سلامة بالعربي أو الإنجليزي، ولو كان للموضوع فيديو "
        "هيتعرض مع الإجابة. اكتب «قائمة» لعرض كل المواضيع."
    )
    welcome_en = (
        "Welcome to the health and safety assistant.\n\n"
        "Ask any safety question in English or Arabic. If the topic has a video, "
        "it plays with the answer. Type «menu» to see the available topics."
    )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "id": "welcome",
            "html": True,
            "content": (
                f"<div dir='rtl' style='text-align:right'>{answer_to_html(welcome_ar)}</div>"
                "<div style='height:10px'></div>"
                f"<div>{answer_to_html(welcome_en)}</div>"
            ),
        }
    )

for index, message in enumerate(st.session_state.messages):
    message.setdefault("id", f"m{index}")
    render_message(message)

pending = st.session_state.pop("pending", None)
typed = st.chat_input("اسأل عن السلامة… / Ask about safety…")
question = (pending or typed or "").strip()

if question:
    user_message = {"role": "user", "content": question, "id": f"u{len(st.session_state.messages)}"}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    with st.spinner("بيدور على الإجابة… / Searching…"):
        reply = answer_question(question)
    reply["id"] = f"a{len(st.session_state.messages)}"
    st.session_state.messages.append(reply)
    render_message(reply)
