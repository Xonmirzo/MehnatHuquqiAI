
import asyncio
import logging
import os
import re
import sqlite3
from pathlib import Path

from aiohttp import web
from aiogram import Bot, Dispatcher
from aiogram.filters import CommandStart
from aiogram.types import Message
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from google import genai
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "mehnat_baza.db"

BOT_TOKEN = os.getenv("BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

WEBHOOK_PATH = "/webhook"
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "").rstrip("/")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "")
PORT = int(os.getenv("PORT", "10000"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN topilmadi.")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY topilmadi.")
if not WEBHOOK_URL:
    raise RuntimeError("WEBHOOK_URL topilmadi.")
if not WEBHOOK_SECRET:
    raise RuntimeError("WEBHOOK_SECRET topilmadi.")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
gemini = genai.Client(api_key=GEMINI_API_KEY)

CYRILLIC_MAP = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g",
    "д": "d", "е": "e", "ё": "yo", "ж": "j",
    "з": "z", "и": "i", "й": "y", "к": "k",
    "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "x", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "'",
    "ы": "i", "ь": "", "э": "e", "ю": "yu",
    "я": "ya", "қ": "q", "ғ": "g", "ҳ": "h",
    "ў": "o"
})


def normalize(text):
    text = text.lower().translate(CYRILLIC_MAP)
    text = (
        text.replace("o‘", "o")
        .replace("o'", "o")
        .replace("g‘", "g")
        .replace("g'", "g")
        .replace("ʻ", "'")
    )
    return re.findall(r"[a-z0-9]+", text)


SYNONYMS = {
    "ikki tashkilot": "o'rindoshlik tashqi o'rindoshlik asosiy ish joyi qo'shimcha ish",
    "ikkita tashkilot": "o'rindoshlik tashqi o'rindoshlik asosiy ish joyi qo'shimcha ish",
    "bir necha tashkilot": "o'rindoshlik tashqi o'rindoshlik ichki o'rindoshlik",
    "boshqa tashkilot": "tashqi o'rindoshlik boshqa ish beruvchi",
    "qo'shimcha ish": "o'rindoshlik tashqi o'rindoshlik",
    "ishdan bo'shatish": "mehnat shartnomasini bekor qilish",
    "ta'til": "yillik mehnat ta'tili dam olish vaqti",
    "ta'til puli": "o'rtacha ish haqi ta'til uchun haq",
    "ish haqi": "mehnatga haq to'lash ish haqi",
    "intizomiy jazo": "intizomiy javobgarlik hayfsan jarima",
    "shtat qisqarishi": "xodimlar soni shtatlar qisqarishi",
    "homilador": "homiladorlik va tug'ish ta'tili",
    "sinov muddati": "dastlabki sinov mehnat shartnomasi"
}


def expand_query(question):
    expanded = question.lower().translate(CYRILLIC_MAP)
    for phrase, additions in SYNONYMS.items():
        if phrase in expanded:
            expanded += " " + additions

    if (
        ("tashkilot" in expanded or "korxona" in expanded)
        and ("xodim" in expanded or "ishla" in expanded)
    ):
        expanded += (
            " o'rindoshlik tashqi o'rindoshlik "
            "ichki o'rindoshlik asosiy ish joyi"
        )
    return expanded


def load_documents():
    if not DB_PATH.exists():
        logger.error("Huquqiy baza topilmadi: %s", DB_PATH)
        return []

    try:
        with sqlite3.connect(DB_PATH) as conn:
            rows = conn.execute("""
                SELECT title, article, content, url
                FROM chunks
            """).fetchall()

        return [
            {
                "title": row[0] or "",
                "article": row[1] or "",
                "content": row[2] or "",
                "url": row[3] or ""
            }
            for row in rows
        ]
    except sqlite3.Error:
        logger.exception("Ma'lumotlar bazasini o'qishda xato")
        return []


def search_documents(question, limit=10):
    documents = load_documents()
    if not documents:
        return []

    corpus = [
        normalize(
            item["title"] + " " +
            item["article"] + " " +
            item["content"]
        )
        for item in documents
    ]

    if not any(corpus):
        return []

    query = normalize(expand_query(question))
    if not query:
        return []

    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query)
    ranked = sorted(
        zip(scores, documents),
        key=lambda item: item[0],
        reverse=True
    )

    results = []
    for score, document in ranked:
        if score <= 0:
            continue
        result = document.copy()
        result["score"] = float(score)
        results.append(result)
        if len(results) >= limit:
            break

    return results


SYSTEM_PROMPT = """
Siz O'zbekiston Respublikasi mehnat huquqi bo'yicha
ixtisoslashgan virtual huquqiy yordamchisiz.

QAT'IY TALABLAR:
1. Mavjud bo'lmagan qonun, modda yoki normani o'ylab topmang.
2. Hujjat matnida bo'lmagan ma'lumotni qonun normasi sifatida ko'rsatmang.
3. Savolga aloqador moddalarni o'zaro bog'lab tahlil qiling.
4. Zarur norma topilmasa, qonunchilikda bunday norma yo'q demang.
   Bazada tegishli ma'lumot topilmaganini ayting.
5. Har bir huquqiy xulosada modda raqami, hujjat nomi
   va mavjud bo'lsa rasmiy havolani ko'rsating.
6. Hujjatning amaldagi tahriri tasdiqlanmagan bo'lsa,
   bu haqda ogohlantiring.
7. Oddiy savollarga qisqa, murakkab savollarga batafsil javob bering.
8. Foydalanuvchi lotinda so'rasa lotinda, kirillda so'rasa
   kirillda javob bering.
9. Aloqasiz moddalarni javobga qo'shmang.
10. Siz davlat organi yoki sud emas, huquqiy yordamchisiz.

Javob tartibi:
- Savolga qisqa javob.
- Huquqiy asos.
- Tegishli moddalar tahlili.
- Amaliy xulosa.
- Rasmiy manbalar.
"""


def build_context(results):
    sections = []
    for item in results:
        sections.append(
            "HUJJAT: " + item["title"] + "\n" +
            "MODDA: " + item["article"] + "\n" +
            "MATN:\n" + item["content"] + "\n" +
            "MANBA: " + item["url"]
        )
    return "\n\n--------------------------\n\n".join(sections)


async def generate_answer(question, results):
    if not results:
        return (
            "Savolingizga tegishli huquqiy norma hozirgi "
            "ma'lumotlar bazasidan topilmadi.\n\n"
            "Bu qonunchilikda bunday norma mavjud emas degani emas."
        )

    prompt = f"""
{SYSTEM_PROMPT}

TOPILGAN HUQUQIY HUJJATLAR:
{build_context(results)}

FOYDALANUVCHI SAVOLI:
{question}

Faqat taqdim etilgan hujjatlarga tayanib javob bering.
"""

    try:
        response = await asyncio.to_thread(
            gemini.models.generate_content,
            model=GEMINI_MODEL,
            contents=prompt
        )
        answer = getattr(response, "text", None)
        return answer.strip() if answer else "Javob tayyorlanmadi."
    except Exception:
        logger.exception("Gemini bilan bog'lanishda xato")
        return "Sun'iy intellekt xizmatiga ulanishda xatolik yuz berdi."


def split_message(text, limit=4000):
    parts = []
    while len(text) > limit:
        position = text.rfind("\n", 0, limit)
        if position < 1000:
            position = limit
        parts.append(text[:position])
        text = text[position:].lstrip()
    if text:
        parts.append(text)
    return parts


@dp.message(CommandStart())
async def start_handler(message: Message):
    await message.answer(
        "Assalomu alaykum!\n\n"
        "Men O'zbekiston Respublikasi mehnat qonunchiligi "
        "bo'yicha virtual yordamchiman.\n\n"
        "Mehnat huquqiga oid savollaringizni yuboring."
    )


@dp.message()
async def question_handler(message: Message):
    question = (message.text or "").strip()

    if not question:
        await message.answer("Savolingizni matn ko'rinishida yuboring.")
        return

    if len(question) > 5000:
        await message.answer("Savolingiz juda uzun. Qisqartirib yuboring.")
        return

    await bot.send_chat_action(
        chat_id=message.chat.id,
        action="typing"
    )

    try:
        results = await asyncio.to_thread(search_documents, question)
        logger.info(
            "Savol: %s | Topilgan hujjatlar: %s",
            question, len(results)
        )
        answer = await generate_answer(question, results)
        for part in split_message(answer):
            await message.answer(part)
    except Exception:
        logger.exception("Savolni qayta ishlashda xato")
        await message.answer("Texnik xatolik yuz berdi. Keyinroq urinib ko'ring.")


async def health_check(request):
    return web.Response(text="MehnatHuquqiAI ishlayapti.")


def main():
    app = web.Application()
    app.router.add_get("/", health_check)

    webhook_handler = SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
        secret_token=WEBHOOK_SECRET
    )
    webhook_handler.register(app, path=WEBHOOK_PATH)
    setup_application(app, dp, bot=bot)

    async def on_startup(application):
        await bot.set_webhook(
            url=WEBHOOK_URL + WEBHOOK_PATH,
            secret_token=WEBHOOK_SECRET,
            drop_pending_updates=False
        )
        logger.info("Webhook o'rnatildi: %s", WEBHOOK_URL + WEBHOOK_PATH)
        if DB_PATH.exists():
            logger.info("Huquqiy baza topildi: %s", DB_PATH)
        else:
            logger.error("Huquqiy baza topilmadi: %s", DB_PATH)

    app.on_startup.append(on_startup)
    logger.info("MehnatHuquqiAI Render webhook rejimida ishga tushmoqda...")
    web.run_app(app, host="0.0.0.0", port=PORT)


if __name__ == "__main__":
    main()
