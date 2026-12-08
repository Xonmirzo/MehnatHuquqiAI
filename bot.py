import asyncio
import logging
import os
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from google import genai
from rank_bm25 import BM25Okapi


# =========================================================
# SOZLAMALAR
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "mehnat_baza.db"

BOT_TOKEN = os.getenv("BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

WEBHOOK_URL = os.getenv("WEBHOOK_URL", "").rstrip("/")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET")
WEBHOOK_PATH = "/webhook"
PORT = int(os.getenv("PORT", "10000"))

SEARCH_LIMIT = 22
MAX_CHUNKS_PER_ARTICLE = 3
MAX_CONTEXT_CHARS = 42000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


# =========================================================
# ТЕКСТНИ НОРМАЛЛАШ
# =========================================================

CYRILLIC_MAP = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d",
    "е": "e", "ё": "yo", "ж": "j", "з": "z", "и": "i",
    "й": "y", "к": "k", "л": "l", "м": "m", "н": "n",
    "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "x", "ц": "ts", "ч": "ch",
    "ш": "sh", "щ": "sh", "ъ": "", "ы": "i", "ь": "",
    "э": "e", "ю": "yu", "я": "ya",
    "ғ": "g", "қ": "q", "ў": "o", "ҳ": "h",
})


def normalize(text):
    text = str(text or "").lower()

    # Кирилл алифбосини лотинга ўтказиш
    text = text.translate(CYRILLIC_MAP)

    # Турли апострофларни бир хиллаштириш
    text = text.replace("ʻ", "'").replace("’", "'")
    text = text.replace("‘", "'").replace("`", "'")

    # Кўп учрайдиган имло вариантлари
    text = text.replace("megnat", "mehnat")
    text = text.replace("mexnat", "mehnat")
    text = text.replace("mexnat", "mehnat")

    # Фақат ҳарф ва рақамларни қолдириш
    return re.findall(r"[a-z0-9]+", text)


def is_cyrillic(text):
    return bool(re.search(r"[А-Яа-яЁёЎўҚқҒғҲҳ]", text or ""))


# =========================================================
# МАЪЛУМОТЛАР БАЗАСИ
# =========================================================

@lru_cache(maxsize=1)
def load_documents():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Маълумотлар базаси топилмади: {DB_PATH}"
        )

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:
        rows = connection.execute(
            """
            SELECT title, article, content, url
            FROM chunks
            """
        ).fetchall()
    finally:
        connection.close()

    documents = []

    for row in rows:
        item = {
            "title": row["title"] or "",
            "article": row["article"] or "",
            "content": row["content"] or "",
            "url": row["url"] or "",
        }

        if item["content"].strip():
            documents.append(item)

    logger.info("Базадан %s та бўлим юкланди", len(documents))
    return documents


@lru_cache(maxsize=1)
def build_search_index():
    documents = load_documents()

    corpus = []

    for item in documents:
        searchable_text = " ".join([
            item["title"],
            item["article"],
            item["content"],
        ])
        corpus.append(normalize(searchable_text))

    if not corpus:
        raise RuntimeError("Маълумотлар базасида матн топилмади.")

    return documents, BM25Okapi(corpus)


# =========================================================
# САВОЛНИ КЕНГАЙТИРИШ
# =========================================================

SYNONYMS = {
    "mehnat": [
        "ish", "xodim", "ish beruvchi", "mehnat munosabatlari",
        "mehnat qonunchiligi"
    ],
    "shartnoma": [
        "mehnat shartnomasi", "ishga qabul qilish",
        "shartnoma tuzish", "shartnomani rasmiylashtirish"
    ],
    "bekor": [
        "tugatish", "to'xtatish", "ishdan bo'shatish",
        "mehnat shartnomasini bekor qilish"
    ],
    "asoslari": [
        "asos", "sabab", "holat", "qonuniy asos",
        "bekor qilish asoslari"
    ],
    "intizomiy": [
        "intizom", "intizomiy jazo", "hayfsan",
        "jarima", "ishdan bo'shatish"
    ],
    "jazo": [
        "intizomiy jazo", "hayfsan", "jarima",
        "ogohlantirish", "jazo qo'llash"
    ],
    "tartibi": [
        "tartib", "rasmiylashtirish", "muddat",
        "yozma tushuntirish", "buyruq"
    ],
    "ta'til": [
        "mehnat ta'tili", "yillik ta'til",
        "asosiy ta'til", "qo'shimcha ta'til",
        "ta'til davomiyligi"
    ],
    "pedagog": [
        "o'qituvchi", "ta'lim xodimi",
        "pedagog xodim", "uzaytirilgan ta'til"
    ],
    "davlat": [
        "davlat fuqarolik xizmatchisi",
        "davlat xizmati", "davlat organi"
    ],
    "xizmat": [
        "davlat fuqarolik xizmati",
        "davlat xizmatchisi", "xizmat staji"
    ],
    "ish vaqti": [
        "ish vaqtining davomiyligi",
        "qisqartirilgan ish vaqti",
        "to'liqsiz ish vaqti"
    ],
    "ish haqi": [
        "mehnatga haq to'lash", "ish haqi miqdori",
        "o'rtacha ish haqi", "ish haqi saqlanishi"
    ],
}


def expand_query(question):
    tokens = normalize(question)
    expanded = list(tokens)

    for token in tokens:
        for key, values in SYNONYMS.items():
            if token == key or token in normalize(key):
                for value in values:
                    expanded.extend(normalize(value))

    # Саволдаги муҳим ибораларни қўшимча киритиш
    q = " ".join(tokens)

    if "bekor" in q and ("shartnoma" in q or "mehnat" in q):
        expanded.extend(normalize(
            "155 158 159 160 161 164 166 170 "
            "mehnat shartnomasini bekor qilish "
            "taraflar kelishuvi muddat tugashi "
            "xodim tashabbusi ish beruvchi tashabbusi"
        ))

    if "intizom" in q or "jazo" in q or "hayfsan" in q:
        expanded.extend(normalize(
            "312 313 314 315 316 317 "
            "intizomiy jazo qo'llash tartibi "
            "yozma tushuntirish jazo muddati buyruq"
        ))

    if "pedagog" in q or "oqituvchi" in q or "ta'lim" in q:
        expanded.extend(normalize(
            "501 263 pedagog xodim yillik uzaytirilgan "
            "mehnat ta'tili kalendar kun"
        ))

    if "davlat" in q and ("xizmatchi" in q or "xizmat" in q):
        expanded.extend(normalize(
            "54 davlat fuqarolik xizmatchisi "
            "yillik asosiy ta'til xizmat staji"
        ))

    return expanded


# =========================================================
# МАҚСАДЛИ МОДДАЛАР
# =========================================================

def get_target_articles(question):
    tokens = normalize(question)
    q = " ".join(tokens)

    targets = set()

    # Меҳнат шартномасини бекор қилиш
    if "bekor" in q and ("shartnoma" in q or "mehnat" in q):
        targets.update({
            "155", "158", "159", "160",
            "161", "164", "166", "170"
        })

    # Интизомий жазо
    if (
        "intizom" in q
        or "jazo" in q
        or "hayfsan" in q
    ):
        targets.update({
            "312", "313", "314", "315", "316", "317"
        })

    # Педагог ходимлар таътили
    if (
        "pedagog" in q
        or "oqituvchi" in q
        or "ta'lim" in q
    ) and ("ta'til" in q or "dam" in q or "kun" in q):
        targets.add("501")

    # Давлат фуқаролик хизматчиси таътили
    if (
        "davlat" in q
        and ("xizmatchi" in q or "xizmat" in q)
        and ("ta'til" in q or "kun" in q)
    ):
        targets.add("54")

    return targets


def article_has_target(item, targets):
    if not targets:
        return False

    article_text = normalize(
        item["article"] + " " + item["title"]
    )

    for number in targets:
        if number in article_text:
            return True

    return False


# =========================================================
# ҲУҚУҚИЙ ҲУЖЖАТЛАРНИ ҚИДИРИШ
# =========================================================

def search_documents(question, limit=SEARCH_LIMIT):
    documents, bm25 = build_search_index()

    query_tokens = expand_query(question)
    scores = bm25.get_scores(query_tokens)

    targets = get_target_articles(question)

    ranked = []

    for index, score in enumerate(scores):
        item = documents[index]

        final_score = float(score)

        # Саволга тегишли моддаларга қўшимча устуворлик
        if article_has_target(item, targets):
            final_score += 15.0

        ranked.append((final_score, index))

    ranked.sort(key=lambda x: x[0], reverse=True)

    results = []
    article_counts = {}

    for score, index in ranked:
        if score <= 0:
            continue

        item = documents[index]

        article_key = (
            item["title"].strip(),
            item["article"].strip()
        )

        article_counts.setdefault(article_key, 0)

        if article_counts[article_key] >= MAX_CHUNKS_PER_ARTICLE:
            continue

        article_counts[article_key] += 1

        result = dict(item)
        result["score"] = round(score, 3)
        results.append(result)

        if len(results) >= limit:
            break

    logger.info(
        "Қидирув: %s | топилди: %s та | мақсадли моддалар: %s",
        question,
        len(results),
        sorted(targets)
    )

    return results


# =========================================================
# GEMINI УЧУН ҲУҚУҚИЙ КОНТЕКСТ
# =========================================================

SYSTEM_PROMPT = """
Сиз Ўзбекистон Республикасининг меҳнат қонунчилиги бўйича
ихтисослашган ҳуқуқий ёрдамчи ҳисобланасиз.

Сизнинг вазифангиз — фойдаланувчига аниқ, тушунарли ва ҳуқуқий
жиҳатдан асосланган жавоб бериш.

ҚАТЪИЙ ҚОИДАЛАР:

1. Фақат берилган ҳуқуқий ҳужжатлар ва ишончли маълумотларга таянинг.
2. Модда рақами, қарор рақами ёки ҳуқуқий нормани ўйлаб топманг.
3. Агар аниқ ҳуқуқий асос контекстда бўлмаса, буни очиқ айтинг.
4. Саволга алоқадор бир нечта модда бўлса, уларнинг барчасини
   мазмунига қараб кўриб чиқинг.
5. Саволда "асослари" дейилса, фақат умумий таъриф билан чекланманг.
   Қонунчиликда назарда тутилган асосларни алоҳида санаб ўтинг.
6. Саволда "тартиби" дейилса, жараён босқичларини тушунтиринг.
7. Умумий меҳнат қонунчилиги билан давлат фуқаролик хизмати,
   таълим ёки тиббиёт соҳасига оид махсус қоидаларни аралаштирманг.
   Уларни алоҳида кўрсатинг.
8. Қонун нормасининг мазмунини ўзгартириб юборманг.
9. Қонунчиликда истисно ёки махсус шарт бўлса, уни ҳам кўрсатинг.
10. Агар ҳужжатлар ўртасида фарқ бўлса, қайси норма махсус эканини
    ва қайси тоифадаги ходимларга татбиқ этилишини тушунтиринг.
11. Модда рақамини фақат контекстдаги ҳужжатдан аниқ кўрганингизда
    келтиринг.
12. Lex.uz ҳаволаси берилган бўлса, тегишли манбани кўрсатинг.

ЖАВОБ УСЛУБИ:

- Фойдаланувчи лотин ёзувида сўраса, лотинда жавоб беринг.
- Фойдаланувчи кирилл ёзувида сўраса, кириллда жавоб беринг.
- Аввал қисқа ва тўғридан-тўғри жавоб беринг.
- Кейин ҳуқуқий асосларни моддалари билан тушунтиринг.
- Зарур бўлса, амалий тартиб ва муддатларни санаб ўтинг.
- Охирида манбаларни кўрсатинг.
- Ортиқча умумий гаплар ва такрорлардан қочинг.
- Тўлиқ рўйхатни тасдиқлаш учун маълумот етарли бўлмаса,
  уни тўлиқ рўйхат деб кўрсатманг.
"""


def build_context(results):
    parts = []
    current_length = 0

    for number, item in enumerate(results, start=1):
        content = item["content"].strip()

        block = (
            f"\n--- ҲУЖЖАТ {number} ---\n"
            f"Ҳужжат номи: {item['title']}\n"
            f"Модда/бўлим: {item['article']}\n"
            f"Манба: {item['url']}\n"
            f"Матн:\n{content}\n"
        )

        if current_length + len(block) > MAX_CONTEXT_CHARS:
            break

        parts.append(block)
        current_length += len(block)

    return "\n".join(parts)


# =========================================================
# GEMINI ЖАВОБИ
# =========================================================

async def generate_answer(question, results):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY созланмаган.")

    if not results:
        return (
            "Саволингиз бўйича маълумотлар базасидан тегишли "
            "ҳуқуқий ҳужжат топилмади. Саволни бошқача ифодада "
            "ёзиб кўришингиз мумкин."
        )

    client = genai.Client(api_key=GEMINI_API_KEY)

    context = build_context(results)
    script_instruction = (
        "Жавобни ўзбек кирилл ёзувида беринг."
        if is_cyrillic(question)
        else "Javobni o‘zbek lotin yozuvida bering."
    )

    prompt = f"""
{SYSTEM_PROMPT}

{script_instruction}

ФОЙДАЛАНУВЧИ САВОЛИ:
{question}

ҚИДИРУВ НАТИЖАСИДА ТОПИЛГАН ҲУҚУҚИЙ ҲУЖЖАТЛАР:
{context}

Юқоридаги ҳужжатларни диққат билан таҳлил қилинг.
Саволга бевосита алоқадор барча нормаларни ўзаро солиштиринг.
Моддаларни нотўғри боғламанг ва ҳужжатда йўқ нормани қўшманг.

Жавобни қисқа хулоса, ҳуқуқий асос ва зарур бўлса амалий
тушунтириш шаклида тайёрланг.
"""

    response = await asyncio.to_thread(
        client.models.generate_content,
        model=GEMINI_MODEL,
        contents=prompt
    )

    answer = getattr(response, "text", None)

    if not answer:
        return (
            "Ҳозир жавобни шакллантиришда техник муаммо юз берди. "
            "Илтимос, саволни қайта юборинг."
        )

    return answer.strip()


# =========================================================
# УЗУН ЖАВОБНИ БЎЛИБ ЮБОРИШ
# =========================================================

async def send_long_message(message: Message, text):
    max_length = 4000

    while len(text) > max_length:
        split_at = text.rfind("\n", 0, max_length)

        if split_at < 1000:
            split_at = max_length

        await message.answer(text[:split_at].strip())
        text = text[split_at:].strip()

    if text:
        await message.answer(text)


# =========================================================
# TELEGRAM БОТ
# =========================================================

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN Render муҳитида топилмади.")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY Render муҳитида топилмади.")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def start_handler(message: Message):
    await message.answer(
        "Ассалому алайкум!\n\n"
        "Мен Ўзбекистон Республикасининг меҳнат қонунчилиги "
        "бўйича саволларга жавоб берувчи бепул ҳуқуқий ёрдамчиман.\n\n"
        "Меҳнат шартномаси, иш ҳақи, таътил, иш вақти, интизомий "
        "жазо ва бошқа меҳнат ҳуқуқига оид саволларингизни "
        "юборишингиз мумкин.\n\n"
        "Жавоблар ҳуқуқий ҳужжатлар маълумотлар базаси асосида "
        "тайёрланади."
    )


@dp.message(F.text)
async def question_handler(message: Message):
    question = (message.text or "").strip()

    if not question:
        return

    if len(question) > 3000:
        await message.answer(
            "Илтимос, саволингизни қисқароқ шаклда юборинг."
        )
        return

    waiting = await message.answer(
        "Саволингиз ҳуқуқий ҳужжатлар асосида ўрганилмоқда. "
        "Бироз кутинг..."
    )

    try:
        results = await asyncio.to_thread(
            search_documents,
            question
        )

        answer = await generate_answer(question, results)

        await waiting.delete()
        await send_long_message(message, answer)

    except Exception:
        logger.exception("Саволга жавоб беришда хатолик")

        try:
            await waiting.edit_text(
                "Жавоб тайёрлашда техник хатолик юз берди. "
                "Илтимос, бироздан сўнг қайта уриниб кўринг."
            )
        except Exception:
            await message.answer(
                "Жавоб тайёрлашда техник хатолик юз берди."
            )


@dp.message()
async def other_message_handler(message: Message):
    await message.answer(
        "Илтимос, саволингизни матн кўринишида юборинг."
    )


# =========================================================
# RENDER WEBHOOK
# =========================================================

async def on_startup(bot: Bot):
    logger.info("Бот ишга тушмоқда...")

    # Маълумотлар базасини олдиндан текшириш ва индекслаш
    await asyncio.to_thread(build_search_index)

    if not WEBHOOK_URL:
        raise RuntimeError("WEBHOOK_URL созланмаган.")

    webhook_address = WEBHOOK_URL + WEBHOOK_PATH

    await bot.set_webhook(
        url=webhook_address,
        secret_token=WEBHOOK_SECRET or None,
        drop_pending_updates=True
    )

    logger.info("Webhook ўрнатилди: %s", webhook_address)


async def on_shutdown(bot: Bot):
    logger.info("Бот тўхтатилмоқда...")
    await bot.session.close()


async def health_check(request):
    return web.Response(text="MehnatHuquqiAI is running")


async def main():
    app = web.Application()

    app.router.add_get("/", health_check)
    app.router.add_get("/health", health_check)

    dp.startup.register(on_startup)
    dp.shutdown.register(on_shutdown)

    webhook_handler = SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
        secret_token=WEBHOOK_SECRET or None
    )

    webhook_handler.register(
        app,
        path=WEBHOOK_PATH
    )

    setup_application(
        app,
        dp,
        bot=bot
    )

    logger.info("HTTP сервер %s портда ишга тушмоқда", PORT)

    web.run_app(
        app,
        host="0.0.0.0",
        port=PORT
    )


if __name__ == "__main__":
    asyncio.run(main())
