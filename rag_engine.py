"""โมดูลจัดการฐานข้อมูล CSV และระบบค้นหาความรู้ (RAG) พร้อม Vector Index"""
import csv
import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request

# รายชื่อไฟล์ CSV และหมวดหมู่ของแต่ละไฟล์
CSV_SOURCES = [
    {"file": "idea1-energy-saving-assistant.csv", "category": "egat_knowledge"},
    {"file": "idea4-kids-clean-energy-chatbot.csv", "category": "egat_knowledge"},
    {"file": "idea2-electricity-usage-agent.csv", "category": "electricity_calc"},
    {"file": "idea3-carbon-footprint.csv", "category": "carbon_calc"},
]

VECTOR_INDEX_FILE = "vector_index.json"
GEMINI_EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:embedContent"

# เกณฑ์ความคล้าย (Relevance Threshold) แยกตามโหมดเวกเตอร์
GEMINI_THRESHOLD = 0.58
LOCAL_THRESHOLD = 0.175

# คำฟุ่มเฟือยที่ไม่ควรนำมาคิดคะแนนความคล้าย (Stopwords)
THAI_STOPWORDS = {
    "คืออะไร", "คือ", "อะไร", "ยังไง", "อย่างไร", "ทำไม", "บ้าง", "ไหม", "มั้ย",
    "ครับ", "ค่ะ", "นะคะ", "นะครับ", "เรื่อง", "วิธี", "ช่วย", "หน่อย", "อยากรู้", "ดูแล",
}

# คำสำคัญของบทความที่ไม่เกี่ยวกับไฟฟ้า/พลังงาน (กรองข้อมูลไม่เกี่ยวข้องออก)
IRRELEVANT_PATTERNS = ("หมูเด้ง", "สวนสัตว์เปิดเขาเขียว")


def _clean_text(text):
    """ทำความสะอาดข้อความและลดช่องว่างซ้ำ"""
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def _adapt_row(fname, category, row, idx):
    """แปลงแถวจาก CSV ที่มีคอลัมน์ต่างกันให้เป็นรูปแบบมาตรฐานเดียวกัน"""
    if fname in ("idea1-energy-saving-assistant.csv", "idea4-kids-clean-energy-chatbot.csv"):
        title = _clean_text(row.get("title", ""))
        body = _clean_text(row.get("text", ""))
        url = _clean_text(row.get("url", ""))
        topic = _clean_text(row.get("topic", ""))
        if not title and not body:
            return None
        content = f"หัวข้อ: {title}\nหมวดย่อย: {topic}\nเนื้อหา: {body[:900]}"
        return {
            "id": f"{fname}#{idx}",
            "source_file": fname,
            "category": category,
            "title": title or "บทความความรู้ กฟผ.",
            "url": url,
            "content": content,
        }

    if fname == "idea2-electricity-usage-agent.csv":
        appliance = _clean_text(row.get("appliance_th", ""))
        option = _clean_text(row.get("option", ""))
        if not appliance:
            return None
        watt = _clean_text(row.get("watt_each", ""))
        hours = _clean_text(row.get("hours_per_day", ""))
        alt = _clean_text(row.get("label5_alternative", ""))
        save_baht = _clean_text(row.get("baht_per_year_saving", ""))
        save_co2 = _clean_text(row.get("co2_kg_per_year_saving", ""))
        note = _clean_text(row.get("note", ""))
        title = f"{appliance} ({option})" if option else appliance
        content = (
            f"เครื่องใช้ไฟฟ้า: {appliance} | รุ่น/ตัวเลือก: {option} | กำลังไฟ: {watt} วัตต์ | "
            f"ใช้งาน: {hours} ชม./วัน | คำแนะนำเบอร์ 5: {alt or note} | "
            f"ประหยัด: {save_baht or '-'} บาท/ปี | ลดคาร์บอน: {save_co2 or '-'} kg/ปี"
        )
        return {
            "id": f"{fname}#{idx}",
            "source_file": fname,
            "category": category,
            "title": title,
            "url": "",
            "content": content,
        }

    if fname == "idea3-carbon-footprint.csv":
        item = _clean_text(row.get("item_th", ""))
        option = _clean_text(row.get("option", ""))
        if not item:
            return None
        factor = _clean_text(row.get("factor_value", ""))
        unit = _clean_text(row.get("factor_unit", ""))
        watt = _clean_text(row.get("watt", ""))
        co2 = _clean_text(row.get("co2_kg_per_year", ""))
        title = f"{item} ({option})" if option else item
        content = (
            f"รายการคาร์บอน: {item} | ประเภท: {_clean_text(row.get('type', ''))} | ตัวเลือก: {option} | "
            f"ค่า Factor: {factor} {unit} | วัตต์: {watt or '-'} | CO2 ต่อปี: {co2 or '-'} kg"
        )
        return {
            "id": f"{fname}#{idx}",
            "source_file": fname,
            "category": category,
            "title": title,
            "url": "",
            "content": content,
        }

    # กรณีมีไฟล์ CSV ใหม่เพิ่มเข้ามาในอนาคต รองรับอัตโนมัติ
    joined = " | ".join(f"{k}: {_clean_text(v)}" for k, v in row.items() if _clean_text(v))
    if not joined:
        return None
    return {
        "id": f"{fname}#{idx}",
        "source_file": fname,
        "category": category,
        "title": _clean_text(row.get("title") or row.get("name") or fname),
        "url": _clean_text(row.get("url", "")),
        "content": joined[:900],
    }


def load_and_clean_all_csv():
    """รวมข้อมูลจาก CSV ทุกไฟล์ ตรวจสอบแถวว่าง ซ้ำ และข้อมูลที่ไม่เกี่ยวข้อง"""
    cleaned = []
    seen_hashes = set()
    stats = {"total_raw": 0, "skipped_empty_or_short": 0, "skipped_duplicate": 0, "kept": 0}

    for src in CSV_SOURCES:
        fname = src["file"]
        category = src["category"]
        if not os.path.exists(fname):
            continue
        with open(fname, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                stats["total_raw"] += 1
                doc = _adapt_row(fname, category, row, idx)
                if not doc or len(doc["content"]) < 15:
                    stats["skipped_empty_or_short"] += 1
                    continue

                # กรองข้อมูลที่ไม่เกี่ยวข้องกับไฟฟ้าและพลังงาน
                if any(pat in doc["content"] for pat in IRRELEVANT_PATTERNS):
                    stats.setdefault("skipped_irrelevant", 0)
                    stats["skipped_irrelevant"] += 1
                    continue

                # ตรวจสอบข้อมูลซ้ำจากเนื้อหา
                norm_key = re.sub(r"\s+", "", doc["content"].lower())
                dedup_hash = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()
                if dedup_hash in seen_hashes:
                    stats["skipped_duplicate"] += 1
                    continue

                seen_hashes.add(dedup_hash)
                doc["content_hash"] = hashlib.sha256(
                    f"{doc['title']}|{doc['category']}|{doc['content']}".encode("utf-8")
                ).hexdigest()
                cleaned.append(doc)
                stats["kept"] += 1

    return cleaned, stats


def _gemini_embed(text, task_type, api_key):
    """สร้าง Embedding ผ่าน Gemini API (RETRIEVAL_DOCUMENT หรือ RETRIEVAL_QUERY)"""
    url = f"{GEMINI_EMBED_URL}?key={api_key}"
    payload = {
        "model": "models/text-embedding-004",
        "content": {"parts": [{"text": text[:2000]}]},
        "taskType": task_type,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return res["embedding"]["values"]


def _tokenize_thai_ngrams(text):
    """แยกคำเต็ม (ตัดคำฟุ่มเฟือย) และตัวอักษรแบบ 3-grams สำหรับภาษาไทยและอังกฤษ"""
    cleaned = re.sub(r"[^\w\u0E00-\u0E7F]+", " ", text.lower()).strip()
    # ขยายคำย่อ กฟผ. ให้ค้นหาบทความของ กฟผ. ได้ตรงขึ้น
    cleaned = cleaned.replace("กฟผ", "กฟผ การไฟฟ้าฝ่ายผลิตแห่งประเทศไทย")
    tokens = []
    for word in cleaned.split():
        if word in THAI_STOPWORDS:
            continue
        if len(word) >= 2:
            tokens.extend([word, word])
        if len(word) >= 4:
            for i in range(len(word) - 2):
                tokens.append(word[i : i + 3])
    return tokens


def _build_local_tfidf_vector(text, idf_map):
    """สร้างเวกเตอร์ TF-IDF จากข้อความ (ใช้เมื่อยังไม่มี Gemini Embedding Key)"""
    tokens = _tokenize_thai_ngrams(text)
    if not tokens:
        return {}
    tf = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    total = len(tokens)
    vec = {}
    for t, count in tf.items():
        idf = idf_map.get(t, 1.0)
        vec[t] = (count / total) * idf
    return vec


def _cosine_dense(v1, v2):
    """คำนวณ Cosine Similarity สำหรับเวกเตอร์แบบ list (Gemini Embedding)"""
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    return (dot / (n1 * n2)) if n1 and n2 else 0.0


def _cosine_sparse(v1, v2):
    """คำนวณ Cosine Similarity สำหรับเวกเตอร์แบบ dict (TF-IDF)"""
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    dot = sum(val * v2.get(k, 0.0) for k, val in v1.items())
    n1 = math.sqrt(sum(val * val for val in v1.values()))
    n2 = math.sqrt(sum(val * val for val in v2.values()))
    return (dot / (n1 * n2)) if n1 and n2 else 0.0


class VectorKnowledgeBase:
    """จัดการ Vector Index, Incremental Update และการค้นหาด้วย Cosine Similarity"""

    def __init__(self, index_path=VECTOR_INDEX_FILE):
        self.index_path = index_path
        self.mode = "local_tfidf"
        self.idf_map = {}
        self.items = {}  # id -> record + vector
        self.clean_stats = {}
        self.sync_index()

    def _load_saved_index(self):
        """โหลด Vector Index เดิมจากไฟล์ JSON เพื่อไม่ต้องสร้างใหม่ทุกครั้ง"""
        if not os.path.exists(self.index_path):
            return {}
        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.mode = data.get("mode", "local_tfidf")
                self.idf_map = data.get("idf_map", {})
                return data.get("items", {})
        except Exception:
            return {}

    def _save_index(self):
        """บันทึก Vector Index ลงไฟล์ JSON"""
        payload = {
            "mode": self.mode,
            "idf_map": self.idf_map,
            "items": self.items,
        }
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    def sync_index(self):
        """อัปเดต Vector Index เฉพาะเอกสารที่เพิ่มใหม่หรือแก้ไขใน CSV (Incremental Update)"""
        docs, stats = load_and_clean_all_csv()
        self.clean_stats = stats
        saved_items = self._load_saved_index()
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

        # ทดสอบใช้ Gemini Embedding หากมีคีย์ตั้งค่าไว้
        use_gemini = False
        if gemini_key:
            try:
                _gemini_embed("ทดสอบ", "RETRIEVAL_QUERY", gemini_key)
                use_gemini = True
            except Exception:
                use_gemini = False

        target_mode = "gemini_embedding" if use_gemini else "local_tfidf"
        mode_changed = (target_mode != self.mode)
        saved_ver = self.idf_map.get("__ver__")
        version_changed = (len(saved_items) > 0 and saved_ver != 3)
        self.mode = target_mode

        # คำนวณ IDF สำหรับโหมด local_tfidf
        if not use_gemini:
            df_counts = {}
            total_docs = max(len(docs), 1)
            for doc in docs:
                for tok in set(_tokenize_thai_ngrams(f"{doc['title']} {doc['content']}")):
                    df_counts[tok] = df_counts.get(tok, 0) + 1
            self.idf_map = {t: math.log((total_docs + 1) / (df + 1)) + 1.0 for t, df in df_counts.items()}
            self.idf_map["__ver__"] = 3

        new_items = {}
        updated_count = 0
        reused_count = 0

        for doc in docs:
            doc_id = doc["id"]
            old = saved_items.get(doc_id)
            if old and not mode_changed and not version_changed and old.get("content_hash") == doc["content_hash"] and old.get("vector"):
                new_items[doc_id] = old
                reused_count += 1
                continue

            # สร้าง Embedding เฉพาะรายการที่เพิ่มใหม่หรือมีการแก้ไข
            text_for_embed = f"{doc['title']}\n{doc['content']}"
            if use_gemini:
                vec = _gemini_embed(text_for_embed, "RETRIEVAL_DOCUMENT", gemini_key)
            else:
                vec = _build_local_tfidf_vector(text_for_embed, self.idf_map)

            new_items[doc_id] = {**doc, "vector": vec}
            updated_count += 1

        self.items = new_items
        if updated_count > 0 or len(new_items) != len(saved_items) or not os.path.exists(self.index_path):
            self._save_index()

        return {"updated": updated_count, "reused": reused_count, "total": len(self.items), "mode": self.mode}

    def classify_intent(self, query):
        """แยกหมวดคำถามระหว่างความรู้ กฟผ. กับการคำนวณทางไฟฟ้า/คาร์บอน"""
        q = query.lower()
        calc_keywords = ["วัตต์", "watt", "คำนวณ", "คาร์บอน", "co2", "กี่บาท", "หน่วย", "kwh", "ประหยัดเท่าไหร่", "กี่วัตต์"]
        if any(k in q for k in calc_keywords):
            return ["electricity_calc", "carbon_calc", "egat_knowledge"]
        return ["egat_knowledge", "electricity_calc", "carbon_calc"]

    def search(self, query, top_k=4, threshold=None):
        """ค้นหาข้อมูลแบบ Top-K ด้วย Cosine Similarity พร้อมกรองด้วย Threshold และส่ง Debug"""
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if self.mode == "gemini_embedding" and gemini_key:
            q_vec = _gemini_embed(query, "RETRIEVAL_QUERY", gemini_key)
            min_score = GEMINI_THRESHOLD if threshold is None else threshold
            sim_fn = _cosine_dense
        else:
            q_vec = _build_local_tfidf_vector(query, self.idf_map)
            min_score = LOCAL_THRESHOLD if threshold is None else threshold
            sim_fn = _cosine_sparse

        allowed_categories = self.classify_intent(query)
        primary_category = allowed_categories[0]

        scored = []
        for item in self.items.values():
            score = sim_fn(q_vec, item["vector"])
            # ให้คะแนนโบนัสเล็กน้อยกับหมวดหมู่ที่ตรงประเภทคำถาม (แยกความรู้ กฟผ. กับการคำนวณ)
            if item["category"] == primary_category:
                score *= 1.1
            scored.append({
                "id": item["id"],
                "source_file": item["source_file"],
                "category": item["category"],
                "title": item["title"],
                "url": item.get("url", ""),
                "content": item["content"],
                "score": round(score, 4),
                "passed_threshold": score >= min_score,
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        top_candidates = scored[:top_k]
        passed_results = [r for r in top_candidates if r["passed_threshold"]]

        debug_info = {
            "embed_mode": self.mode,
            "primary_category": primary_category,
            "threshold": min_score,
            "top_candidates": [
                {
                    "title": c["title"],
                    "source_file": c["source_file"],
                    "category": c["category"],
                    "score": c["score"],
                    "passed": c["passed_threshold"],
                }
                for c in top_candidates
            ],
        }
        return passed_results, debug_info
