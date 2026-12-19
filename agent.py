"""เซิร์ฟเวอร์สำหรับหน้าเว็บและระบบ RAG (รองรับทั้ง Typhoon API และ Gemini API)"""
import csv
import json
import os
import re
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, HTTPServer

from rag_engine import VectorKnowledgeBase


def load_env(filepath=".env"):
    """อ่านค่า environment variable จากไฟล์ .env"""
    if not os.path.exists(filepath):
        return
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ[key.strip()] = val.strip()


# โหลด .env ก่อนสร้าง Vector Index เพื่อให้ใช้ Key ได้ทันที
load_env()


def load_csv_knowledge():
    """รักษาฟังก์ชันเดิมไว้สำหรับโหลดข้อมูลสรุปจากไฟล์ CSV"""
    records = []
    csv_files = [
        "idea1-energy-saving-assistant.csv",
        "idea2-electricity-usage-agent.csv",
        "idea3-carbon-footprint.csv",
        "idea4-kids-clean-energy-chatbot.csv",
    ]
    for fname in csv_files:
        if not os.path.exists(fname):
            continue
        with open(fname, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                summary = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
                records.append((fname, summary[:400]))
    return records


KNOWLEDGE_RECORDS = load_csv_knowledge()
VECTOR_KB = VectorKnowledgeBase()


def search_context(query, top_k=4):
    """ค้นหาข้อมูลด้วย Vector Cosine Similarity + Threshold (ต่อยอดจากฟังก์ชันเดิม)"""
    results, debug_info = VECTOR_KB.search(query, top_k=top_k)
    if not results:
        return ""
    lines = [
        f"[{r['source_file']} | {r['title']} | score={r['score']}] {r['content']}"
        for r in results
    ]
    return "\n".join(lines)


def try_calculate_electricity(user_message):
    """แยกการคำนวณทางไฟฟ้าและคาร์บอนฟุตพริ้นท์ออกจากคลังความรู้ กฟผ."""
    text = user_message.lower()
    watt_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:วัตต์|w|watt)", text, re.I)
    hour_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:ชม|ชั่วโมง|hr|hour)", text, re.I)
    if (any(k in text for k in ["คาร์บอน", "co2", "คำนวณ", "ค่าไฟ"])) and watt_match and hour_match:
        watt = float(watt_match.group(1))
        hours = float(hour_match.group(1))
        kwh_year = (watt * hours * 365) / 1000.0
        co2_year = kwh_year * 0.475
        baht_year = kwh_year * 4.5
        trees = max(1, round(co2_year / 9.5))
        return {
            "answer": (
                f"ผลการคำนวณเครื่องใช้ไฟฟ้า {watt:g} วัตต์ เปิดวันละ {hours:g} ชม.:\n"
                f"• ใช้ไฟปีละ {kwh_year:,.1f} หน่วย (kWh)\n"
                f"• ค่าไฟประมาณ {baht_year:,.0f} บาท/ปี (ที่ 4.5 บาท/หน่วย)\n"
                f"• ปล่อยคาร์บอน {co2_year:,.1f} kgCO₂/ปี (เทียบเท่าต้นไม้ช่วยดูดซับ ~{trees} ต้น)"
            ),
            "reason": f"คำนวณจากสูตร: ({watt:g}W × {hours:g}ชม. × 365วัน ÷ 1,000) × 0.475 kgCO₂/kWh",
            "sources": [{"source_file": "idea3-carbon-footprint.csv", "title": "ค่าเฉลี่ยไฟฟ้าประเทศ (0.475 kgCO2eq/kWh)", "score": 1.0}],
            "debug": {"mode": "exact_calculator", "threshold": 1.0, "top_candidates": []},
        }
    return None


def _call_typhoon_chat(system_prompt, user_prompt, api_key):
    """เรียก Typhoon API (OpenAI-compatible) สำหรับสร้างคำตอบภาษาไทย"""
    url = "https://api.opentyphoon.ai/v1/chat/completions"
    payload = {
        "model": "typhoon-v2.5-30b-a3b-instruct",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.3,
        "max_tokens": 512,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return res["choices"][0]["message"]["content"]


def _call_gemini_chat(system_prompt, user_prompt, api_key):
    """เรียก Gemini API (ใช้เมื่อตั้งค่า GEMINI_API_KEY ที่ใช้งานได้)"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    payload = {"contents": [{"parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}]}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return res["candidates"][0]["content"]["parts"][0]["text"]


def ask_gemini(user_message):
    """ค้นหาความรู้ด้วย Vector RAG และสร้างคำตอบโดยอ้างอิงข้อมูลจริงเท่านั้น"""
    # 1. ตรวจสอบคำสั่งคำนวณทางไฟฟ้าก่อน (แยกส่วนคำนวณออกจากคลังความรู้)
    calc_result = try_calculate_electricity(user_message)
    if calc_result:
        print(f"[DEBUG] Query='{user_message}' -> Exact Calculator")
        return calc_result

    # 2. ค้นหา Top-K จาก Vector Index พร้อม Threshold
    results, debug_info = VECTOR_KB.search(user_message, top_k=4)
    print(f"[DEBUG] Query='{user_message}' | Mode={debug_info['embed_mode']} | Category={debug_info['primary_category']}")
    for c in debug_info["top_candidates"]:
        print(f"   - score={c['score']} passed={c['passed']} [{c['source_file']}] {c['title']}")

    # 3. หากไม่มีข้อมูลที่ผ่าน Threshold ให้แจ้งว่าไม่พบข้อมูล แทนการสร้างคำตอบเอง
    if not results:
        return {
            "answer": "ขออภัยครับ ไม่พบข้อมูลที่เกี่ยวข้องในฐานข้อมูล กฟผ. ของระบบครับ ลองถามเกี่ยวกับ ฉลากเบอร์ 5, การประหยัดไฟ, พลังงานสะอาด, คาร์บอนฟุตพริ้นท์ หรือ กฟผ. ดูนะครับ",
            "reason": "",
            "sources": [],
            "debug": debug_info,
        }

    # 4. เตรียม Context เฉพาะรายการที่ผ่าน Threshold พร้อมแหล่งที่มา
    context_blocks = []
    sources = []
    for idx, r in enumerate(results, 1):
        context_blocks.append(f"[{idx}] ไฟล์: {r['source_file']} | หัวข้อ: {r['title']}\n{r['content']}")
        sources.append({
            "source_file": r["source_file"],
            "title": r["title"],
            "category": r["category"],
            "url": r["url"],
            "score": r["score"],
        })

    context_text = "\n\n".join(context_blocks)
    system_prompt = (
        "คุณคือ 'น้องไฟฟ้ารู้จริง' ผู้ช่วย AI ด้านพลังงานของ กฟผ. ตอบสุภาพเป็นกันเอง (ลงท้าย 'ครับ') "
        "กฎเหล็ก: ตอบโดยอ้างอิงเฉพาะข้อมูลใน [ข้อมูลอ้างอิงจากฐานข้อมูล] เท่านั้น ห้ามแต่งข้อมูลนอกเหนือจากนี้ "
        "และให้ระบุชื่อไฟล์หรือหัวข้อแหล่งที่มาในคำตอบด้วย"
    )
    user_prompt = f"ข้อมูลอ้างอิงจากฐานข้อมูล:\n{context_text}\n\nคำถามผู้ใช้: {user_message}"

    # 5. เรียก LLM (ใช้ Typhoon API หรือ Gemini API จาก .env)
    typhoon_key = os.environ.get("TYPHOON_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    answer_text = ""

    if typhoon_key:
        try:
            answer_text = _call_typhoon_chat(system_prompt, user_prompt, typhoon_key)
        except Exception as e:
            print(f"[WARN] Typhoon API error: {e}")

    if not answer_text and gemini_key:
        try:
            answer_text = _call_gemini_chat(system_prompt, user_prompt, gemini_key)
        except Exception as e:
            print(f"[WARN] Gemini API error: {e}")

    if not answer_text:
        top = results[0]
        answer_text = f"ข้อมูลจากฐานข้อมูล ({top['source_file']} - {top['title']}):\n{top['content']}"

    return {
        "answer": answer_text,
        "reason": "",
        "sources": sources,
        "debug": debug_info,
    }


class SmartHomeHandler(SimpleHTTPRequestHandler):
    """จัดการหน้าเว็บ, API /api/chat และ /api/reindex"""
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        if self.path == "/api/chat":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            reply = ask_gemini(body.get("message", ""))
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(reply, ensure_ascii=False).encode("utf-8"))
        elif self.path == "/api/reindex":
            sync_info = VECTOR_KB.sync_index()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(sync_info, ensure_ascii=False).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()


if __name__ == "__main__":
    port = 8000
    print(f"สถานะฐานข้อมูล: {VECTOR_KB.clean_stats}")
    print(f"Vector Index ({VECTOR_KB.mode}): {len(VECTOR_KB.items)} รายการ | เปิดเซิร์ฟเวอร์ที่ http://localhost:{port}")
    HTTPServer(("localhost", port), SmartHomeHandler).serve_forever()
