import html
import json
import os
from urllib.parse import urlparse

import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

from live_agent import run_agent
from lyrics import get_timed_lyrics
from songs import SONGS

# Part 1: every chart in figures/, in the order to talk about them (or read them).
# Paths have no extension: the app uses <name>.html if it exists, otherwise <name>.png.
# Each section: (chapter, title, {button label: chart}, what it shows, what it means, show in the 6-minute talk?)
PART1_SECTIONS = [
    # ---------- A. The data
    ("A · The data: from Genius to a clean catalogue", "Songs released per year",
     {"Releases": "figures/catalogue/releases"},
     "All songs of the seven artists downloaded from the Genius API, by release year.",
     "After cleaning, the catalogue has 2,153 songs from 1991 to 2026: the artists cover three decades of rap.", False),
    ("A · The data: from Genius to a clean catalogue", "Cleaning the catalogue",
     {"Cleaning": "figures/catalogue/cleaning"},
     "How many of the 5,705 Genius pages each cleaning rule removed (no release year, unreleased lyrics, remixes "
     "and live versions, interviews, manual exclusions, no annotations, duplicates).",
     "Genius pages mix real songs with copies and non-songs; most removals are pages without a release year "
     "(leaks, unreleased material). 2,153 real songs are left.", True),
    ("A · The data: from Genius to a clean catalogue", "Annotations per artist and per year",
     {"By artist": "figures/catalogue/annotations_by_artist", "By year": "figures/catalogue/annotations_by_year",
      "Artist × year": "figures/catalogue/annotations_heatmap"},
     "How many Genius annotations the catalogue has, by artist, by song year, and both at once (heatmap).",
     "Annotations are very unevenly spread: some artists and years are far more annotated than others "
     "(for example J. Cole in 2026). This is why the sample is balanced by artist.", False),
    ("A · The data: from Genius to a clean catalogue", "Are annotation counts normal?",
     {"Normality": "figures/catalogue/normality"},
     "The distribution of annotations per song, checked with the Shapiro-Wilk test.",
     "Strongly skewed (p < 0.001): most songs have few annotations and a few have very many (mean 18.3 > median 15). "
     "So we use rank-based tests, which do not assume a normal distribution.", False),
    # ---------- B. The sample
    ("B · The sample: 232 study songs", "Do artists differ in annotations per song?",
     {"Kruskal-Wallis": "figures/sample/2_kruskal_artists", "Mean ranks": "figures/sample/2b_mean_ranks"},
     "Kruskal-Wallis test on annotations per song across the seven artists, and each artist's mean rank "
     "(songs ranked from least to most annotated).",
     "Artists differ (H = 29.6, p < 0.001), but the effect is small (ε² = 0.013): from Nas (mean rank 815) to "
     "Tyler (1,041). Balancing the sample at 30 songs per artist keeps any artist from dominating.", False),
    ("B · The sample: 232 study songs", "How many lyrics do we need?",
     {"Power": "figures/sample/3_power"},
     "Power analysis: how many paired lyrics are needed to detect a small, medium or large difference between two "
     "models 80% of the time.",
     "About 206 for a small difference (13 for a large one), so 210 lyrics (30 per artist) is enough.", False),
    ("B · The sample: 232 study songs", "Is the sample representative?",
     {"Sample vs not chosen": "figures/sample/5_ks_sample_vs_not_chosen",
      "1,000 repeated draws": "figures/sample/6_simulation_medians"},
     "Kolmogorov-Smirnov test comparing the sampled songs with the songs not chosen; then the whole draw repeated "
     "1,000 times.",
     "No difference (D = 0.053, p = 0.66; medians 18.5 vs 19). Over 1,000 draws the typical median is 19 and only "
     "3% fail the test (5% expected by chance): the sampling method is not biased.", True),
    ("B · The sample: 232 study songs", "The 22 hand-picked songs",
     {"Mann-Whitney": "figures/sample/7_mann_whitney_hand_picked"},
     "Mann-Whitney test comparing the 22 songs added by hand with the random sample.",
     "Hand-picked songs are far more annotated (median 30 vs 18.5, p < 0.001), so they are kept out of the "
     "sampling checks.", False),
    # ---------- C. The evaluation set
    ("C · The evaluation set: 210 annotations", "Review status of the annotations",
     {"Status by period": "figures/annotations/1_status_by_period",
      "Annotations by year": "figures/annotations/2_annotations_by_year"},
     "How many annotations are reviewed by Genius editors or still pending, by song period, and how many "
     "annotations come from each year.",
     "Recent songs have mostly pending annotations: they had less time to be reviewed. This is why pending "
     "annotations were kept (and checked later, in section E).", False),
    ("C · The evaluation set: 210 annotations", "Annotations per song",
     {"Per song": "figures/sample/8_annotations_per_song"},
     "How many of the 210 evaluation annotations come from each song.",
     "The draw is per artist, not per song, so the 210 annotations come from 116 songs and some songs give "
     "several. They are not fully independent: a limitation.", False),
    # ---------- D. Results
    ("D · Results: three models, 210 lyrics", "How the judge scored the models",
     {"Meaning (%)": "figures/judge_meaning_percent", "Key points (%)": "figures/judge_key_points_percent",
      "Meaning": "figures/judge_meaning", "Key points": "figures/judge_key_points"},
     "A fourth, blind LLM (Nemotron 3 Ultra) compared each answer with the Genius annotation: meaning (1-5), "
     "key points (1-5).",
     "All models get the general meaning (mean 2.8-3.3) but miss most specific references (key points 1.9-2.4). "
     "Gemini has the most top scores: 39% of its answers get a 5 on meaning, about 24% for the others.", True),
    ("D · Results: three models, 210 lyrics", "Which differences are real?",
     {"Effect sizes": "figures/effect_sizes"},
     "22 rank-based tests: Kruskal-Wallis (do the three differ?), Mann-Whitney (which pair?) and Cochran's Q "
     "(yes/no results), corrected with Holm (a less strict Bonferroni). Effect size = how often the first model's "
     "answer scores higher (0.50 = tie).",
     "4 of 22 tests stay significant: Gemini captures more key points than Qwen and gpt-oss (wins 59% of pairs), "
     "and gpt-oss beats Qwen on TF-IDF. Gemini's lead on meaning does not survive the correction. So Gemini is "
     "chosen for the agent.", True),
    ("D · Results: three models, 210 lyrics", "Word overlap with Genius",
     {"ROUGE-1": "figures/distribution_rouge1", "ROUGE-2": "figures/distribution_rouge2",
      "ROUGE-L": "figures/distribution_rougeL", "BLEU": "figures/distribution_bleu"},
     "Shared single words (ROUGE-1), word pairs (ROUGE-2), longest shared sequence (ROUGE-L), shared phrases (BLEU).",
     "Low for every model (ROUGE-1 about 0.23, BLEU about 2/100): the models explain in their own words, so these "
     "metrics say little here. The boxes overlap almost completely.", True),
    ("D · Results: three models, 210 lyrics", "Similarity of meaning",
     {"Sentence-BERT": "figures/distribution_sentence_embed", "Word vectors": "figures/distribution_word_vectors",
      "TF-IDF": "figures/distribution_tfidf"},
     "Metrics past exact words: TF-IDF (shared rare words), GloVe word vectors, Sentence-BERT (whole-text meaning).",
     "Sentence-BERT medians around 0.5: clearly the same topic. Word vectors put almost everything near 0.7, so they "
     "barely separate the models.", False),
    ("D · Results: three models, 210 lyrics", "The search test (BM25)",
     {"BM25 top-1": "figures/bm25_top1"},
     "Each answer is used as a search query among all 210 annotations: is its own annotation ranked first?",
     "Yes 40-47% of the time, against 0.5% by chance: the answers are specific to the right lyric.", False),
    # ---------- E. Checks
    ("E · Checking the evaluation", "Does answer length matter?",
     {"Length vs ROUGE-1": "figures/length_vs_rouge1"},
     "Answer length against ROUGE-1: longer answers could share more words by chance.",
     "Barely (Spearman correlation 0.07-0.21): length does not explain the scores.", False),
    ("E · Checking the evaluation", "Reviewed vs pending references",
     {"Reviewed vs pending": "figures/reviewed_vs_pending_judge"},
     "Judge scores when the Genius reference is reviewed (139) or still pending (71).",
     "Answers do not score lower against pending annotations, so keeping them does not bias the comparison.", False),
    ("E · Checking the evaluation", "Recent and older songs",
     {"Recent (2020+)": "figures/recent_songs_judge", "Older": "figures/older_songs_judge"},
     "Judge scores for the 50 annotations from songs released in 2020 or later, and for the 160 older ones "
     "(separate charts, same axes, because the groups are so different in size).",
     "Similar scores: recent songs are not a special weakness, although 50 annotations are few.", False),
]

# Part 2 charts, made by src/visualization/agent_charts.py, shown in this order
AGENT_CHARTS = [
    ("figures/agent/01_agent_vs_gemini.json", 350,
     "1 · Did web search help?",
     "For each of the 210 lyrics we compare the judge's score for the agent with the score for Gemini alone "
     "(the same model, with the lyric only). Blue = the agent did better, grey = same score, orange = worse. "
     "The comparison is paired, so this is fairer than comparing two averages.",
     "The agent improves some lyrics and worsens others, and many do not change. On average meaning goes from "
     "3.25 to 3.44 and key points from 2.40 to 2.54: a small gain. We describe the distributions only; "
     "we did not run a statistical test on this comparison."),
    ("figures/agent/02_judge_scores.json", 380,
     "2 · Where the gain comes from",
     "Share of answers that got each judge score, from 1 (wrong) to 5 (fully right), for Gemini alone and the agent. "
     "Judge scores only take a few values, so we show the whole distribution instead of a mean or a box plot.",
     "Compare the two rows: more blue on the right means more top scores, more orange on the left means more wrong "
     "answers. Key points stay low for both: even with the web, the specific references Genius explains are hard to find."),
    ("figures/agent/03_made_up_rate.json", 340,
     "3 · Made-up facts",
     "Share of answers the judge flagged as containing an invented fact. The dot is the rate, the line is the 95% "
     "confidence interval (where the real rate probably lies, with only 210 answers).",
     "The agent is flagged more often (24% vs 16%), but this is probably partly an artifact: the judge does not see "
     "the song title or artist, and the agent states many more concrete facts found on the web (albums, people, "
     "samples), so it has more to be checked on. Some flags can still be real mistakes from unreliable sources."),
    ("figures/agent/04_agent_behaviour.json", 500,
     "4 · What the agent did",
     "Left: how many search rounds the agent used before writing (at most 3). "
     "Right: the websites its search results came from (Genius is blocked).",
     "In total the agent made 747 searches for 210 lyrics (3.6 per lyric) and never used Genius. The websites show "
     "where its context comes from, which explains both its gains and its risks: fan discussions and videos are "
     "rich in context but not always reliable."),
]

st.set_page_config(page_title="Bar for Bar", layout="wide", initial_sidebar_state="collapsed")

# ---------- page style: hide Streamlit's default bar, our fonts, full width ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap');
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stSidebarCollapsedControl"] { display: none; }
.stApp { background: #0E0F12; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent; position: relative; z-index: 1; }
.block-container { padding: 2.2rem 3rem 1rem; max-width: none; }
html, body, [class*="css"] { font-family: Inter, system-ui, sans-serif; }
.brand { display: flex; align-items: center; gap: 14px; margin-bottom: 4px; }
.brand-name { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 34px; letter-spacing: -0.02em; color: #F2F2F0; }
.tagline { color: #B0B5BC; font-size: 16px; margin: 0 0 18px 0; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid rgba(255,255,255,.08); }
.stTabs [data-baseweb="tab"] { font-family: 'Space Grotesk', sans-serif; font-size: 17px; font-weight: 500; padding: 10px 16px; }
/* live agent card */
.live-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 22px; color: #F2F2F0; margin: 8px 0 2px; }
.live-sub { color: #B0B5BC; font-size: 14px; margin: 0 0 10px; }
.live-card { background: rgba(23,25,30,.55); border: 1px solid rgba(255,255,255,.08); border-left: 3px solid #F5A524;
             border-radius: 18px; padding: 22px 26px; margin-top: 10px; }
.live-card .label { font-size: 12px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: #F5A524; }
.live-card .quote { font-family: 'Space Grotesk', sans-serif; font-size: 20px; font-weight: 500; color: #F2F2F0; margin: 8px 0; }
.live-card .expl { font-size: 16px; line-height: 1.65; color: #E2E4E7; margin: 0 0 12px; }
.live-card .chip { display: inline-block; font-size: 12.5px; padding: 5px 11px; margin: 0 6px 6px 0; border-radius: 999px;
                   background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.1); color: #E2E4E7; text-decoration: none; }
.live-card .chip:hover { border-color: #F5A524; }
/* Part 1 chapters */
.p1-chapter { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 15px; letter-spacing: .12em;
              text-transform: uppercase; color: #F5A524; margin: 44px 0 0; padding-top: 18px;
              border-top: 1px solid rgba(255,255,255,.12); }
/* Part 2 tab */
.p2-intro { color: #E2E4E7; font-size: 16px; line-height: 1.6; max-width: 980px; margin: 4px 0 18px; }
.p2-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 24px; color: #F2F2F0; margin: 26px 0 6px; }
.p2-text { color: #C9CCD1; font-size: 15.5px; line-height: 1.6; max-width: 980px; margin: 0 0 6px; }
.p2-text b { color: #F5A524; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="brand">
  <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#F5A524" stroke-width="2" aria-hidden="true">
    <path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>
  </svg>
  <span class="brand-name">Bar for Bar</span>
</div>
<p class="tagline">Rap lyrics explained line by line, by an AI agent that reads the web first.</p>
""", unsafe_allow_html=True)


def set_background(video_id):
    """Blurred, darkened song cover behind the whole page (changes with the song)."""
    cover = f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg"
    st.markdown(f"""
    <style>
    .stApp::before {{
        content: ""; position: fixed; inset: -100px; z-index: 0; pointer-events: none;
        background: url('{cover}') center / cover no-repeat;
        filter: blur(80px) saturate(1.4); opacity: .45;
    }}
    .stApp::after {{
        content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
        background: radial-gradient(ellipse at 30% 0%, rgba(14,15,18,.15), rgba(14,15,18,.88) 75%);
    }}
    </style>
    """, unsafe_allow_html=True)


@st.cache_data
def load_lyrics(artist, song, lyrics_file):
    """Use the lyrics saved by prepare_songs.py (same line numbers, no internet needed);
    download them from LRCLIB only if they are not saved yet."""
    path = os.path.join("data", "app", lyrics_file)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return get_timed_lyrics(artist, song)


def load_explanations(file_name):
    """Explanations made by the agent in advance (data/app/<song>.json). Empty until prepared."""
    path = os.path.join("data", "app", file_name)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {int(k): v for k, v in json.load(f).items()}  # json keys are strings → line numbers


def to_js(value):
    """Python data → JavaScript, safe to put inside a <script> tag."""
    return json.dumps(value).replace("</", "<\\/")


PLAYER_HTML = """
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>
  body { margin: 0; background: transparent; color: #F2F2F0; font-family: Inter, system-ui, sans-serif; }
  .wrap { display: flex; gap: 36px; height: 700px; }
  .left { flex: 0 0 520px; display: flex; flex-direction: column; gap: 18px; }
  #player { width: 520px; height: 293px; border-radius: 16px; overflow: hidden; background: rgba(23,25,30,.6);
            box-shadow: 0 20px 60px rgba(0,0,0,.45); }
  .title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 32px; letter-spacing: -0.01em; }
  .sub { font-size: 16px; color: #B0B5BC; margin-top: 4px; }
  .bar { height: 5px; background: rgba(255,255,255,.12); border-radius: 3px; overflow: hidden; }
  .fill { height: 5px; width: 0%; background: #F5A524; transition: width .2s linear; }
  .times { display: flex; justify-content: space-between; font-family: 'JetBrains Mono', monospace; font-size: 12.5px;
           color: #B0B5BC; margin-top: 8px; }
  .lyrics { flex: 1; overflow-y: auto; position: relative; padding: 40px 8px 320px; scrollbar-width: none;
            -webkit-mask-image: linear-gradient(transparent, #000 12%, #000 80%, transparent);
            mask-image: linear-gradient(transparent, #000 12%, #000 80%, transparent); }
  .lyrics::-webkit-scrollbar { display: none; }

  /* lyric lines: dimmed by default, spotlight on the current one */
  .line { display: flex; align-items: center; gap: 16px; padding: 10px 14px; border-radius: 12px; cursor: pointer; max-width: 86%;
          font-family: 'Space Grotesk', sans-serif; font-size: 23px; font-weight: 500; color: #FFFFFF;
          opacity: .35; transform-origin: left center; transition: opacity .3s, transform .3s, background .3s; }
  .line:hover { opacity: .75; }
  .line.near { opacity: .6; }
  .line.active { opacity: 1; font-weight: 700; transform: scale(1.12); background: rgba(255,255,255,.06); }
  .line .t { font-family: 'JetBrains Mono', monospace; font-size: 12.5px; width: 44px; flex-shrink: 0; color: #B0B5BC; }

  /* explained lines: glowing, gently pulsing amber dot */
  .dot { width: 9px; height: 9px; border-radius: 5px; background: #F5A524; flex-shrink: 0;
         box-shadow: 0 0 10px rgba(245,165,36,.8); animation: pulse 2.4s ease-in-out infinite; }
  @keyframes pulse { 0%, 100% { opacity: .55; transform: scale(.85); } 50% { opacity: 1; transform: scale(1.15); } }

  /* explanation card: glass, with an amber accent bar when a line is explained */
  .panel { flex: 0 0 400px; background: rgba(23,25,30,.55); backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
           border: 1px solid rgba(255,255,255,.08); border-left: 3px solid rgba(255,255,255,.08); border-radius: 18px;
           padding: 26px; display: flex; flex-direction: column; gap: 16px; align-self: flex-start; transition: border-color .3s; }
  .panel.explained { border-left-color: #F5A524; }
  .label { font-size: 12px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: #F5A524; }
  .quote { font-family: 'Space Grotesk', sans-serif; font-size: 21px; font-weight: 500; line-height: 1.35; }
  .expl { font-size: 16px; line-height: 1.65; color: #E2E4E7; margin: 0; }
  .muted { font-size: 14px; color: #B0B5BC; margin: 0; line-height: 1.5; }

  /* sources: clickable pills that open the page */
  .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip { font-size: 12.5px; padding: 5px 11px; border-radius: 999px; text-decoration: none;
          background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.1); color: #E2E4E7; transition: border-color .2s; }
  .chip:hover { border-color: #F5A524; color: #FFFFFF; }
  button { align-self: flex-start; background: none; border: 1px solid rgba(255,255,255,.18); color: #F2F2F0; border-radius: 9px;
           padding: 9px 14px; font-size: 14px; cursor: pointer; font-family: inherit; }
  button:hover { border-color: #F5A524; }
</style>

<div class="wrap">
  <div class="left">
    <div id="player"></div>
    <div>
      <div class="title">__TITLE__</div>
      <div class="sub">__ARTIST__ · __ALBUM__</div>
    </div>
    <div>
      <div class="bar"><div class="fill" id="fill"></div></div>
      <div class="times"><span id="now">0:00</span><span id="total">0:00</span></div>
    </div>
    <p class="muted">Click a line to jump to it. Lines with a glowing dot have an explanation.</p>
  </div>
  <div class="lyrics" id="lyrics"></div>
  <div class="panel" id="panel"></div>
</div>

<script>
const LINES = __LINES__;
const START_LINE = __START_LINE__;  // line just explained live (-1 = none)
const EXPL = __EXPL__;
let player = null, current = -1, showBaseline = false;
const fmt = s => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");

// a short site name for a source link, e.g. "en.wikipedia.org" -> "wikipedia.org"
function siteName(href) {
  try { return new URL(href).hostname.replace(/^(www|en|m)\\./, ""); } catch (e) { return "source"; }
}

// build the lyric lines
const box = document.getElementById("lyrics");
LINES.forEach((line, i) => {
  const row = document.createElement("div");
  row.className = "line"; row.id = "l" + i;
  const t = document.createElement("span"); t.className = "t"; t.textContent = fmt(line.time);
  const txt = document.createElement("span"); txt.textContent = line.text;
  row.append(t, txt);
  if (EXPL[i]) { const d = document.createElement("span"); d.className = "dot"; row.append(d); }
  row.onclick = () => { if (player) { player.seekTo(line.time, true); player.playVideo(); } };
  box.append(row);
});

// the explanation panel for the current line
function renderPanel() {
  const panel = document.getElementById("panel");
  panel.innerHTML = "";
  const e = current >= 0 ? EXPL[current] : null;
  panel.classList.toggle("explained", !!e);
  const add = (tag, cls, text) => { const el = document.createElement(tag); el.className = cls; el.textContent = text; panel.append(el); return el; };
  add("div", "label", "What it means");
  if (current < 0) { add("p", "muted", "Press play: the explanation of each line appears here."); return; }
  add("div", "quote", "\\u201C" + LINES[current].text + "\\u201D");
  if (!e) { add("p", "muted", Object.keys(EXPL).length ? "No explanation for this line." : "Explanations for this song are not generated yet."); return; }
  add("p", "expl", e.explanation);

  if ((e.sources || []).length) {
    add("p", "muted", "Sources the agent read");
    const chips = document.createElement("div"); chips.className = "chips";
    const seen = new Set();
    e.sources.forEach(s => {
      const href = typeof s === "string" ? s : s.href;
      const name = siteName(href);
      if (seen.has(name)) return;  // one pill per website
      seen.add(name);
      const a = document.createElement("a");
      a.className = "chip"; a.textContent = name; a.href = href; a.target = "_blank"; a.rel = "noopener";
      if (s.title) a.title = s.title;  // full page title on hover
      chips.append(a);
    });
    panel.append(chips);
  }

  if (e.baseline) {
    const b = document.createElement("button");
    b.textContent = showBaseline ? "Hide lyric-only answer" : "Compare with lyric-only answer";
    b.onclick = () => { showBaseline = !showBaseline; renderPanel(); };
    panel.append(b);
    if (showBaseline) { add("p", "muted", "Gemini with the lyric only (Part 1):"); add("p", "expl", e.baseline); }
  }
}

// highlight a line and scroll it to the middle
function show(i) {
  current = i;
  document.querySelectorAll(".line").forEach((el, k) => {
    el.classList.toggle("active", k === i);
    el.classList.toggle("near", Math.abs(k - i) === 1);
  });
  if (i >= 0) {
    const el = document.getElementById("l" + i);
    box.scrollTo({ top: el.offsetTop - box.clientHeight / 2 + el.clientHeight / 2, behavior: "smooth" });
  }
  renderPanel();
}

// check the song's time 5 times a second and follow along
function tick() {
  if (!player || !player.getCurrentTime) return;
  const state = player.getPlayerState ? player.getPlayerState() : -1;
  if (START_LINE >= 0 && (state === -1 || state === 5)) return;  // not playing yet: keep the live line on screen
  const t = player.getCurrentTime(), total = player.getDuration() || 0;
  document.getElementById("now").textContent = fmt(t);
  document.getElementById("total").textContent = fmt(total);
  document.getElementById("fill").style.width = total ? (100 * t / total) + "%" : "0%";
  let i = -1;
  for (let k = 0; k < LINES.length; k++) { if (LINES[k].time <= t + 0.15) i = k; else break; }
  if (i !== current) show(i);
}

window.onYouTubeIframeAPIReady = () => {
  player = new YT.Player("player", {
    videoId: "__VIDEO__",
    playerVars: START_LINE >= 0 ? { rel: 0, start: Math.floor(LINES[START_LINE].time), autoplay: 1 } : { rel: 0 },
    events: { onReady: () => setInterval(tick, 200) },
  });
};
const tag = document.createElement("script");
tag.src = "https://www.youtube.com/iframe_api";
document.head.append(tag);
if (START_LINE >= 0) show(START_LINE); else renderPanel();
</script>
"""


def listen_along():
    choice = st.segmented_control("Song", list(SONGS), default="PRIDE.", label_visibility="collapsed")
    if choice is None:  # clicking the selected button again un-selects it
        choice = "PRIDE."
    info = SONGS[choice]
    set_background(info["youtube"])

    lines = load_lyrics(info["artist"], info["song"], info["lyrics_file"])
    if not lines:
        st.error("No timed lyrics found for this song.")
        return

    explanations = load_explanations(info["file"])
    live_lines = st.session_state.setdefault("live_lines", {}).setdefault(info["file"], {})
    start_line = st.session_state.get("start_line", {}).get(info["file"], -1)
    page = (PLAYER_HTML
            .replace("__LINES__", to_js(lines))
            .replace("__EXPL__", to_js({**explanations, **live_lines}))  # live answers win
            .replace("__START_LINE__", str(start_line))
            .replace("__VIDEO__", info["youtube"])
            .replace("__TITLE__", info["song"])
            .replace("__ARTIST__", info["artist"])
            .replace("__ALBUM__", info["album"]))
    components.html(page, height=720)
    live_box(info, lines, explanations)


def site(url):
    return urlparse(url).hostname.removeprefix("www.") if url else "source"


def card(label, lyric, explanation, sources):
    """An explanation card, in the same style as the player panel."""
    by_site = {}
    for s in sources:  # one pill per website
        by_site.setdefault(site(s["href"]), s)
    chips = "".join(f'<a class="chip" href="{html.escape(s["href"])}" target="_blank" title="{html.escape(s.get("title", ""))}">'
                    f'{html.escape(name)}</a>' for name, s in by_site.items())
    st.markdown(f'''<div class="live-card"><div class="label">{label}</div>
        <div class="quote">“{html.escape(lyric)}”</div>
        <p class="expl">{html.escape(explanation)}</p>{chips}</div>''', unsafe_allow_html=True)


def live_box(info, lines, explanations):
    """Pick any line (or type one) and watch the agent explain it, step by step."""
    st.markdown('<div class="live-title">Ask the agent live</div>'
                '<p class="live-sub">The agent plans searches, reads the web (Genius blocked), checks if it has enough, then explains.</p>',
                unsafe_allow_html=True)
    fmt = lambda s: f"{int(s // 60)}:{int(s % 60):02d}"
    col_line, col_own, col_button = st.columns([3, 2, 1], vertical_alignment="bottom")
    pick = col_line.selectbox("Line", range(len(lines)), key=f"pick_{info['file']}",
                              format_func=lambda i: f"{fmt(lines[i]['time'])}   {lines[i]['text']}")
    own = col_own.text_input("…or type a lyric", key=f"own_{info['file']}")
    run = col_button.button("Run agent now", type="primary", use_container_width=True)

    lyric = own.strip() or lines[pick]["text"]
    live = st.session_state.setdefault("live", {})
    key = (info["file"], lyric)

    if run:
        try:
            steps = []
            with st.status("The agent is working…", expanded=True) as status:
                for event in run_agent(lyric, info["artist"], info["song"]):
                    if event["step"] == "plan":
                        steps.append("**Plan** · searches: " + ", ".join(f"“{q}”" for q in event["queries"]))
                    elif event["step"] == "search":
                        sites = ", ".join(sorted({site(r["url"]) for r in event["results"]})) or "nothing found"
                        steps.append(f"**Search · round {event['round']}** · “{event['query']}” → "
                                     f"{len(event['results'])} pages ({sites})")
                    elif event["step"] == "check":
                        steps.append("**Check** · enough material, writing the explanation" if event["enough"]
                                     else f"**Check** · not enough yet, new search: “{event['query']}”")
                    else:
                        live[key] = {**event, "steps": steps}
                        continue
                    st.write(steps[-1])
                status.update(label=f"Done in {live[key]['seconds']} s", state="complete", expanded=False)
        except Exception as error:
            st.warning(f"The live call failed ({type(error).__name__}). "
                       "This happens with the free API limits or bad Wi-Fi; the prepared answer is shown instead.")
        else:
            if not own.strip():  # a line of the song: show it in the player too, starting from that line
                result = live[key]
                st.session_state["live_lines"][info["file"]][pick] = {
                    "explanation": result["explanation"], "sources": result["sources"]}
                st.session_state.setdefault("start_line", {})[info["file"]] = pick
                st.rerun()

    if key in live:
        result = live[key]
        with st.expander(f"How the agent got there ({result['seconds']} s)"):
            for step in result["steps"]:
                st.write(step)
        card("Live answer", lyric, result["explanation"], result["sources"])
    prepared = None if own.strip() else explanations.get(pick)
    if prepared:
        if key in live:
            with st.expander("Answer prepared before the demo"):
                card("Prepared answer", lyric, prepared["explanation"], prepared.get("sources", []))
        elif run:  # live failed: fall back to the prepared one
            card("Prepared answer", lyric, prepared["explanation"], prepared.get("sources", []))


def chart_section(charts):
    """Plotly charts saved as JSON, in order, each with a short 'what it shows' and 'what it means'."""
    for path, title, what, meaning in charts:
        explain(title, what, meaning)
        if os.path.exists(path):
            # drawn natively (not in an iframe), so legends and sizes are right
            st.plotly_chart(pio.read_json(path), use_container_width=True, theme=None,
                            config={"displayModeBar": False}, key=path)
        else:
            st.warning(f"Chart not found: {path}. Run the chart script in src/visualization/ first.")


def explain(title, what, meaning):
    st.markdown(f'<div class="p2-title">{title}</div>'
                f'<p class="p2-text"><b>What it shows.</b> {what}</p>'
                f'<p class="p2-text"><b>What it means.</b> {meaning}</p>', unsafe_allow_html=True)


@st.cache_data
def figure_from_html(path):
    """Read a chart saved with Plotly's write_html and rebuild the figure, so Streamlit can draw it
    directly (charts inside embedded pages break legends and sizes)."""
    with open(path) as f:
        page = f.read()
    start = page.rfind("Plotly.newPlot(")  # the last one is the chart (the first may be inside plotly.js)
    if start < 0:
        return None
    decoder, i = json.JSONDecoder(), start + len("Plotly.newPlot(")
    values = []
    for _ in range(3):  # the div id, the data, the layout
        while page[i] in " \n\t,":
            i += 1
        value, i = decoder.raw_decode(page, i)
        values.append(value)
    return {"data": values[1], "layout": values[2]}


def show_chart(stem, key):
    """Draw figures/<...>.html natively if it exists, otherwise show the .png."""
    if os.path.exists(stem + ".html"):
        figure = figure_from_html(stem + ".html")
        if figure is not None:
            st.plotly_chart(figure, use_container_width=True, theme=None,
                            config={"displayModeBar": False}, key=key)
            return
    if os.path.exists(stem + ".png"):
        st.image(stem + ".png", use_container_width=True)
    else:
        st.warning(f"Chart not found: {stem}.html / .png")


def results():
    st.markdown(
        '<p class="p2-intro">Part 1 asks how well three free LLMs explain rap lyrics when they see <b>only the lyric</b>. '
        'Gemini 3.5 Flash-Lite, Qwen 3.8 27B and gpt-oss 20B explained the same 210 lyrics (30 per artist, '
        '7 artists), and each answer was compared with the Genius annotation of that lyric. '
        'The charts follow the story: data, sample, evaluation set, results, checks.</p>', unsafe_allow_html=True)
    chapter, number = None, 0
    for this_chapter, title, files, what, meaning, star in PART1_SECTIONS:
        if this_chapter != chapter:
            chapter = this_chapter
            st.markdown(f'<div class="p1-chapter">{chapter}</div>', unsafe_allow_html=True)
        number += 1
        explain(f"{number} · {title}", what, meaning)
        labels = list(files)
        pick = labels[0]
        if len(labels) > 1:
            pick = st.segmented_control(title, labels, default=labels[0], key=f"pick_{title}",
                                        label_visibility="collapsed") or labels[0]
        show_chart(files[pick], key=f"chart_{title}")
    st.markdown('<div class="p2-title">In short</div><p class="p2-text">The models understand the general meaning '
                'but miss most specific references. They are similar on most measures; the one real difference is '
                'that Gemini captures more key points.</p>', unsafe_allow_html=True)


def agent_results():
    st.markdown(
        '<p class="p2-intro">Part 2 turns Gemini, the best model of Part 1, into an <b>agent</b>: it plans web searches '
        '(Genius blocked), reads the results, checks if it has enough (up to 3 rounds) and then explains the lyric. '
        'Here we compare it with Gemini alone on the same 210 lyrics, using the same judge and prompt as in Part 1.</p>',
        unsafe_allow_html=True)
    chart_section([(p, t, w, m) for p, _, t, w, m in AGENT_CHARTS])
    st.markdown('<div class="p2-title">In short</div><p class="p2-text">Searching the web helps a little, '
                'and it brings new risks (unreliable sources). Its real value is in the app: '
                'each explanation comes with the sources it used, so the listener can check them.</p>',
                unsafe_allow_html=True)


PAGES = {"Listen along": listen_along, "Part 1: results": results, "Part 2: the agent": agent_results}
page = st.segmented_control("Page", list(PAGES), default="Listen along", key="page",
                            label_visibility="collapsed") or "Listen along"
st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
PAGES[page]()
