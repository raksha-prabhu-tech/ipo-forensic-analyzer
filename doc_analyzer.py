# doc_analyzer.py
import os
import re
import math
from collections import Counter
import PyPDF2
import textwrap

# Try to import openai; if missing or no API key, we'll fall back to rule-based analysis.
try:
    import openai
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False

# Utility: extract text from an uploaded PDF-like file object
def extract_text_from_pdf(file) -> str:
    """
    file: a file-like object (BytesIO) from Streamlit uploader
    Returns string with whole PDF text.
    """
    reader = PyPDF2.PdfReader(file)
    text_parts = []
    for page in reader.pages:
        txt = page.extract_text()
        if txt:
            text_parts.append(txt)
    return "\n\n".join(text_parts)

# Utility: chunk text into N-char chunks for LLM
def chunk_text(text, max_chars=3000):
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        # try to break at newline/space before end for better chunks
        if end < len(text):
            breakpoint = text.rfind("\n", start, end)
            if breakpoint <= start:
                breakpoint = text.rfind(" ", start, end)
            if breakpoint > start:
                end = breakpoint
        chunks.append(text[start:end].strip())
        start = end
    return chunks

# Structured prompt template (we ask LLM to return a JSON-ish block we can parse easily)
PROMPT_INSTRUCTIONS = """
You are a forensic IPO analyst. For the provided chunk of the IPO prospectus (DRHP), identify potential governance, management, and accounting red flags and rate them on a 0-100 scale where 0 = no concern and 100 = extreme concern.
Return ONLY a compact JSON object (no extra chatty text) with this exact schema:
{{
  "chunk_id": <int>,
  "transparency_score": <0-100>,
  "management_risk": <0-100>,
  "accounting_redflag": <0-100>,
  "tone_optimism": <0-100>,
  "summary": "<one-line summary>"
}}

Rules for scores:
- higher number = higher risk (for tone_optimism, higher means more promotional/optimistic language which is a caution)
- look for words like: "we believe", "we expect", "non-GAAP", "pro forma", "adjusted EBITDA", "related party", "promoter", "audit committee", "resign", "lawsuit", "material weakness", "subsidiary", "off-balance", "one-time", "exceptional", "associate", "group company".
- If you cannot find any red flag in chunk, put 0 for respective score.

Now analyze this chunk:
---CHUNK---
{chunk}
---END---
"""

# Parse simplified JSON-like string returned by LLM safely
import json

def parse_llm_response(s: str):
    # LLM is asked to return JSON; try direct parse; fallback to regex extraction
    s = s.strip()
    try:
        return json.loads(s)
    except Exception:
        # fallback: extract numbers and summary with regex (best effort)
        # find numbers in order for the known keys
        nums = re.findall(r"[-+]?\d*\.\d+|\d+", s)
        # take first four numbers as scores
        out = {}
        keys = ["transparency_score", "management_risk", "accounting_redflag", "tone_optimism"]
        for i, k in enumerate(keys):
            out[k] = float(nums[i]) if i < len(nums) else 0.0
        # summary: last quoted text or remainder of string
        m = re.search(r'"summary"\s*:\s*"(.*?)"', s, re.DOTALL)
        if m:
            out["summary"] = m.group(1)[:300].replace("\n"," ")
        else:
            out["summary"] = s[:300].replace("\n"," ")
        return out

# Call OpenAI on each chunk (if available)
def analyze_text_with_openai(full_text, model="gpt-4o-mini", max_chunk_chars=3000):
    if not OPENAI_AVAILABLE:
        raise RuntimeError("OpenAI library not available")
    api_key = os.getenv("OPENAI_API_KEY", None)
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in environment")
    openai.api_key = api_key

    chunks = chunk_text(full_text, max_chars=max_chunk_chars)
    results = []
    for i, ch in enumerate(chunks):
        prompt = PROMPT_INSTRUCTIONS.format(chunk=ch)
        # Use ChatCompletion API (adjust if your environment uses different API)
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role":"system", "content":"You are a concise forensic IPO analyst."},
                {"role":"user", "content": prompt}
            ],
            temperature=0.0,
            max_tokens=400
        )
        text_out = resp['choices'][0]['message']['content'].strip()
        parsed = parse_llm_response(text_out)
        parsed['chunk_id'] = i
        results.append(parsed)
    return results

# RULE-BASED fallback analyzer (quick, deterministic)
def rules_based_analysis(full_text):
    text = full_text.lower()
    words = Counter(re.findall(r"\b\w+\b", text))
    total_words = sum(words.values()) if words else 1

    # signals
    promos = sum(words[w] for w in ["we", "believe", "expect", "aim", "intend", "plan", "will", "project", "forecast"])
    non_gaap = sum(words[w] for w in ["non-gaap", "nongaap", "adjusted", "pro-forma", "proforma", "adjustment", "adjustments"])
    related = sum(words[w] for w in ["related-party", "related", "relatedparty", "promoter", "associate", "affiliate", "group"])
    audit_words = sum(words[w] for w in ["auditor", "resign", "resigned", "resignation", "adverse", "qualified", "disclaimer", "material", "weakness", "investigation", "penalty", "lawsuit", "litigation"])
    complex_struct = sum(words[w] for w in ["subsidiary", "stepdown", "spv", "special", "purpose", "vehicle", "consolidated", "off-balance", "offbalance"])
    legal = sum(words[w] for w in ["court", "claim", "settlement", "penalty"])

    # crude scoring heuristics (map to 0-100)
    def norm(x, scale):
        return min(100, int( (x / scale) * 100 ))

    transparency_score = norm(promos, max(1, total_words/50))  # more promos -> lower transparency (higher risk)
    management_risk = norm(related + audit_words // 2 + legal, 5)
    accounting_redflag = norm(non_gaap + complex_struct + audit_words//2, 5)
    tone_optimism = norm(promos, max(1, total_words/40))

    # short summary
    top_signals = []
    if non_gaap > 0: top_signals.append("Uses non-GAAP/pro forma metrics")
    if related > 0: top_signals.append("Related-party / promoter terms present")
    if audit_words > 0: top_signals.append("Audit/resignation/litigation language found")
    if complex_struct > 0: top_signals.append("Complex group/SPV language present")
    if promos > 0: top_signals.append("Promotional / optimistic tone")

    summary = "; ".join(top_signals[:5]) if top_signals else "No obvious textual red flags in this chunk."
    return [{
        "chunk_id": 0,
        "transparency_score": transparency_score,
        "management_risk": management_risk,
        "accounting_redflag": accounting_redflag,
        "tone_optimism": tone_optimism,
        "summary": summary
    }]

# Top-level analyze function for app
def analyze_pdf_file(file_obj):
    """
    file_obj: uploaded file from Streamlit file_uploader
    Returns dict:
      {
        "text": <full text>,
        "per_chunk": [ {chunk results}, ... ],
        "aggregated": { averaged scores },
        "summary": "..."
      }
    """
    full_text = extract_text_from_pdf(file_obj)
    per_chunk = []
    # Try OpenAI if available & API key present, else fallback
    try:
        if OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            per_chunk = analyze_text_with_openai(full_text)
        else:
            per_chunk = rules_based_analysis(full_text)
    except Exception as e:
        # fallback gracefully
        per_chunk = rules_based_analysis(full_text)

    # aggregate
    agg = {"transparency_score":0,"management_risk":0,"accounting_redflag":0,"tone_optimism":0}
    for c in per_chunk:
        agg["transparency_score"] += float(c.get("transparency_score",0))
        agg["management_risk"] += float(c.get("management_risk",0))
        agg["accounting_redflag"] += float(c.get("accounting_redflag",0))
        agg["tone_optimism"] += float(c.get("tone_optimism",0))
    n = max(1, len(per_chunk))
    for k in agg:
        agg[k] = agg[k] / n

    # build a composite textual risk (0-100)
    # higher = worse. weigh accounting & management heavier.
    composite_textual = (0.35*agg["accounting_redflag"] + 0.35*agg["management_risk"] + 0.15*agg["transparency_score"] + 0.15*agg["tone_optimism"])
    agg["composite_textual"] = composite_textual

    # build a short human summary from chunk summaries
    summaries = [c.get("summary","") for c in per_chunk if c.get("summary")]
    short_summary = " | ".join(summaries[:3]) if summaries else "No summary available."

    return {
        "text": full_text,
        "per_chunk": per_chunk,
        "aggregated": agg,
        "summary": short_summary
    }
