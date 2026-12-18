"""Text for synthetic samples.

Kazakh modes (each fights a specific failure we measured on LightOnOCR):
  natural     real Kazakh sentences (Wikipedia)                       -> normal reading
  misspelled  Kazakh letters swapped for Russian lookalikes (Қ->К ...) -> copy what is printed, don't "fix" it
  pseudo      made-up words + real words with one confusable letter   -> no word to guess: must read ұ/ү, ң/н, ғ/г
  entities    names, patronymics, addresses, dates, IDs, amounts       -> rare words, where guessing fails most

Russian and English modes (keep the base model's skills; the pilot fine-tune wrote тенге as теңге):
  ru, en                    Wikipedia sentences
  ru_entities, en_entities  the same kinds of details as Kazakh documents use, written the Russian/English way:
                            Kazakh names without Kazakh letters (Жумабаев Нурлан Серикович), тенге, ИИН/БИН, IBAN
"""

from __future__ import annotations

import random
from pathlib import Path

from kzocr.common import DATA_DIR, KZ_TO_RU_LOOKALIKE

TEXT_DIR = DATA_DIR / "text"
LOWER = "аәбвгғдеёжзийкқлмнңоөпрстуұүфхһцчшщъыіьэюя"
KZ_LOWER = "әғқңөұүһі"
VOWELS = set("аәеёиоөуұүыіэюя")
# Visually confusable pairs used to "mutate" real words into near-words.
CONFUSABLE = {"у": "ұү", "ұ": "үу", "ү": "ұу", "н": "ң", "ң": "н", "г": "ғ", "ғ": "г", "к": "қ", "қ": "к",
              "о": "ө", "ө": "о", "а": "ә", "ә": "а", "и": "і", "і": "иы", "х": "һ", "һ": "х", "ы": "і"}
CITIES = ["Алматы", "Астана", "Шымкент", "Қарағанды", "Ақтөбе", "Тараз", "Павлодар", "Өскемен", "Семей",
          "Атырау", "Қостанай", "Қызылорда", "Орал", "Петропавл", "Ақтау", "Түркістан", "Көкшетау",
          "Талдықорған", "Екібастұз", "Жезқазған", "Теміртау", "Қонаев", "Балқаш", "Сәтбаев", "Жаңаөзен"]
STREETS = ["Абай", "Төле би", "Бөгенбай батыр", "Қабанбай батыр", "Жамбыл", "Әйтеке би", "Қазыбек би",
           "Сәтбаев", "Бұқар жырау", "Әл-Фараби", "Құрманғазы", "Желтоқсан", "Тәуелсіздік", "Мәңгілік Ел",
           "Сарыарқа", "Қонаев", "Ғабит Мүсірепов", "Шоқан Уәлиханов", "Мұхтар Әуезов", "Ыбырай Алтынсарин"]
MONTHS = ["қаңтар", "ақпан", "наурыз", "сәуір", "мамыр", "маусым", "шілде", "тамыз", "қыркүйек", "қазан",
          "қараша", "желтоқсан"]
FIRST = ["Айгерім", "Нұрсұлтан", "Ғалия", "Ерғали", "Жәнібек", "Сәуле", "Құралай", "Мөлдір", "Әсел", "Дәурен",
         "Бауыржан", "Гүлнұр", "Ұлжан", "Тоғжан", "Арман", "Қуаныш", "Нұрлан", "Шолпан", "Айбек", "Ләззат",
         "Ғабит", "Әлихан", "Мұхтар", "Жұлдыз", "Ақбота", "Өмірзақ", "Серік", "Бекзат", "Дана", "Әйгерім"]
SURNAMES = ["Нұрәлиев", "Әбдіғалиев", "Сұлтанбеков", "Қасымов", "Жұмабаев", "Төлегенов", "Мұқанов",
            "Сәрсенбаев", "Құдайбергенов", "Ғаббасов", "Өтебаев", "Бекмұхамедов", "Ыбыраев", "Әуезов",
            "Есенғазиев", "Қожахметов", "Тұрсынбаев", "Шәкенов", "Үсенов", "Ахметов"]
PHRASES = ["АНЫҚТАМА", "ХАБАРЛАМА", "БҰЙРЫҚ", "ӨТІНІШ", "ШЕШІМ", "ХАТТАМА", "ҚҰЖАТТАР ТІЗІЛІМІ",
           "Берілген күні", "Жауапты маман", "Мөр орны", "Басшы", "Орынбасары", "Мекенжайы", "Туған күні",
           "Тегі, аты, әкесінің аты", "Құжат нөмірі", "Анықтама берілген жері", "Қолы", "Келісілді",
           "Бекітемін", "Негізгі мәліметтер", "Ескерту", "Қосымша", "Тіркеу нөмірі"]
FIELDS = ["Тегі", "Аты", "Әкесінің аты", "Туған күні", "Туған жері", "Мекенжайы", "ЖСН", "Телефон",
          "Құжат нөмірі", "Берілген күні", "Лауазымы", "Ұйым", "Сомасы", "Мерзімі", "Мәртебесі"]

LANGS = ("kk", "ru", "en")
KK_MODES = ("natural", "misspelled", "pseudo", "entities")


def to_russian_spelling(text: str) -> str:
    """Kazakh names as Russian documents write them: Нұрсұлтан -> Нурсултан, Әбдіғалиев -> Абдигалиев."""
    return "".join(KZ_TO_RU_LOOKALIKE.get(c, c) for c in text)


RU_MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
             "ноября", "декабря"]
EN_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
RU_CITIES = ["Алматы", "Астана", "Шымкент", "Караганда", "Актобе", "Тараз", "Павлодар", "Усть-Каменогорск", "Семей",
             "Атырау", "Костанай", "Кызылорда", "Уральск", "Петропавловск", "Актау", "Туркестан", "Кокшетау",
             "Талдыкорган", "Экибастуз", "Жезказган", "Темиртау", "Конаев", "Балхаш", "Сатпаев", "Жанаозен"]
RU_STREETS = ["Абая", "Толе би", "Богенбай батыра", "Кабанбай батыра", "Жамбыла", "Айтеке би", "Казыбек би",
              "Сатпаева", "Бухар жырау", "Аль-Фараби", "Курмангазы", "Желтоксан", "Достык", "Республики",
              "Мангилик Ел", "Сарыарка", "Гоголя", "Пушкина", "Байтурсынова", "Розыбакиева"]
EN_CITIES = ["Almaty", "Astana", "Shymkent", "Karaganda", "Aktobe", "Taraz", "Pavlodar", "Oskemen", "Semey",
             "Atyrau", "Kostanay", "Kyzylorda", "Oral", "Aktau", "Turkistan", "London", "Dubai", "Frankfurt"]
EN_STREETS = ["Abay Ave.", "Dostyk Ave.", "Al-Farabi Ave.", "Satpayev St.", "Tole Bi St.", "Kabanbay Batyr Ave.",
              "Zheltoksan St.", "Mangilik El Ave.", "Baitursynov St.", "Nazarbayev Ave.", "Rozybakiyev St."]
RU_FIRST_M = ["Сергей", "Андрей", "Дмитрий", "Алексей", "Игорь", "Владимир", "Николай", "Виктор", "Евгений", "Олег"]
RU_FIRST_F = ["Елена", "Ольга", "Наталья", "Татьяна", "Ирина", "Светлана", "Марина", "Юлия", "Анна", "Людмила"]
RU_SURNAMES = ["Иванов", "Петров", "Смирнов", "Ким", "Попов", "Кузнецов", "Федоров", "Морозов", "Волков", "Пак",
               "Соколов", "Лебедев", "Ли", "Новиков", "Шевченко", "Ткаченко"]
RU_PATRONYMIC_BASES = ["Сергеев", "Петров", "Николаев", "Александров", "Викторов", "Иванов", "Владимиров"]
RU_FIELDS = ["Фамилия", "Имя", "Отчество", "Дата рождения", "Место рождения", "Адрес", "ИИН", "БИН", "Телефон",
             "Номер документа", "Дата выдачи", "Должность", "Организация", "Сумма", "Срок", "Статус", "Банк",
             "БИК", "ИИК", "Кбе", "КНП", "Назначение платежа", "Основание"]
EN_FIELDS = ["Full name", "Date of birth", "Address", "Phone", "Document No.", "Date of issue", "Position",
             "Company", "Amount", "Term", "Status", "Bank", "BIC", "Account", "BIN", "Reference", "Purpose of payment"]
RU_PHRASES = ["СПРАВКА", "УВЕДОМЛЕНИЕ", "ПРИКАЗ", "ЗАЯВЛЕНИЕ", "РЕШЕНИЕ", "ПРОТОКОЛ", "ДОГОВОР",
              "АКТ ВЫПОЛНЕННЫХ РАБОТ", "СЧЕТ НА ОПЛАТУ", "ПЛАТЕЖНОЕ ПОРУЧЕНИЕ", "Дата выдачи",
              "Ответственный исполнитель", "М.П.", "Согласовано", "Утверждаю", "Примечание", "Приложение",
              "Регистрационный номер", "Бухгалтерский баланс", "Отчет о прибылях и убытках",
              "Пояснительная записка", "Инвестиционный меморандум"]
EN_PHRASES = ["CERTIFICATE", "NOTICE", "ORDER", "APPLICATION", "DECISION", "MINUTES", "AGREEMENT", "INVOICE",
              "STATEMENT OF ACCOUNT", "PAYMENT ORDER", "Date of issue", "Responsible officer", "Approved", "Note",
              "Annex", "Registration No.", "Balance sheet", "Income statement", "Notes to the financial statements"]
ORG_FORMS = {"kk": ["АҚ", "ЖШС", "ЖК", "ММ", "ШЖҚ РМК"], "ru": ["АО", "ТОО", "ИП", "ГУ", "РГП на ПХВ", "КГП"],
             "en": ["JSC", "LLP", "Ltd.", "LLC", "PLC"]}
ORG_WORDS = {"kk": ["Қазақтелеком", "Қазмұнайгаз", "Халық Банкі", "Отбасы банк", "Самұрық-Қазына", "Бәйтерек",
                    "Ақмола Жарық", "Шығыс Энерго", "Қарағанды Құрылыс", "Алатау Сервис"],
             "ru": ["Казахтелеком", "КазМунайГаз", "Народный Банк", "Цеснабанк", "Самрук-Казына", "Байтерек",
                    "Акмола Жарык", "Восток Энерго", "Карагандинский Строй", "Алатау Сервис"],
             "en": ["Kazakhtelecom", "KazMunayGas", "Halyk Bank", "Samruk-Kazyna", "Baiterek", "Air Astana",
                    "Kaspi Bank", "Alatau Service", "Steppe Capital", "Caspian Logistics"]}
SIGN_LABELS = {"kk": ["Басшы", "Орынбасары", "Жауапты маман", "Директор", "Бас бухгалтер", "Басқарма Төрағасы"],
               "ru": ["Руководитель", "Заместитель", "Ответственный исполнитель", "Директор", "Главный бухгалтер",
                      "Председатель Правления"],
               "en": ["Director", "Deputy Director", "Responsible officer", "Chief Executive Officer",
                      "Chief Accountant", "Chairman of the Board"]}
# Blanks to fill in by hand. "{u}" becomes a run of underscores.
BLANKS = {"kk": ["Қолы {u}", "Күні «{s}» {u} 20{s} ж.", "Т.А.Ә. {u}", "{sign} {u}    {sign} {u}", "Мөр орны {u}"],
          "ru": ["Подпись {u}", "Дата «{s}» {u} 20{s} г.", "Ф.И.О. {u}", "{sign} {u}    {sign} {u}", "М.П. {u}",
                 "{sign} {u} / {u} /"],
          "en": ["Signature {u}", "Date {u}", "Full name {u}", "{sign} {u}    {sign} {u}", "Seal {u}"]}
TOC_TITLES = {"kk": ["МАЗМҰНЫ", "Мазмұны"], "ru": ["СОДЕРЖАНИЕ", "Содержание", "ОГЛАВЛЕНИЕ"],
              "en": ["CONTENTS", "Table of Contents", "Contents"]}
PAGE_NUMBER = {"kk": ["{n}", "- {n} -", "{n}-бет", "{n} бет / {t}"], "ru": ["{n}", "- {n} -", "Страница {n} из {t}", "стр. {n}"],
               "en": ["{n}", "- {n} -", "Page {n} of {t}", "{n} / {t}"]}
TABLE_HEADERS = {"kk": [["Көрсеткіштер атауы", "Жол коды", "Есепті кезең", "Өткен кезең"],
                        ["Атауы", "Саны", "Бағасы", "Сомасы"], ["Р/с №", "Атауы", "Мерзімі", "Сомасы, мың теңге"]],
                 "ru": [["Наименование показателей", "Код строки", "На конец периода", "На начало периода"],
                        ["Наименование", "Кол-во", "Цена", "Сумма"], ["№ п/п", "Наименование", "Срок", "Сумма, тыс. тенге"]],
                 "en": [["Item", "Note", "31 December 2024", "31 December 2023"], ["Description", "Qty", "Price", "Amount"],
                        ["No.", "Name", "Term", "Amount, KZT thousand"]]}


RU_TO_LAT = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                     ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s",
                      "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya"]))


def translit(text: str) -> str:
    """Russian-spelled name -> Latin, the way Kazakh passports write it (Жумабаев -> Zhumabayev, roughly)."""
    out = []
    for c in text:
        lat = RU_TO_LAT.get(c.lower(), c)
        out.append(lat.capitalize() if c.isupper() else lat)
    return "".join(out)


def kz_iban(rng: random.Random) -> str:
    """A KZ IBAN with valid mod-97 check digits (20 characters: KZ, 2 check digits, 3-digit bank code, 13 chars)."""
    acct = "".join(rng.choice("0123456789") for _ in range(13))
    if rng.random() < 0.3:  # many KZ accounts carry the currency code: KZ86125KZT5004100100
        acct = "KZT" + acct[3:]
    bban = f"{rng.randint(100, 999)}{acct}"
    num = int("".join(str(int(c, 36)) for c in bban + "KZ00"))
    return f"KZ{98 - num % 97:02d}{bban}"


def number_style(rng: random.Random, lang: str) -> dict:
    """One table uses one style: the thousands separator and whether amounts have decimals."""
    return {"sep": ("," if lang == "en" else " ") if rng.random() < 0.85 else "",
            "dec": rng.random() < 0.25}


def number(rng: random.Random, lang: str, signed: bool = True, style: dict | None = None) -> str:
    """A financial-statement number: grouped thousands, sometimes decimals, sometimes negative."""
    style = style or {"sep": "," if lang == "en" else rng.choice([" ", " ", ""]), "dec": rng.random() < 0.25}
    v = int(10 ** rng.uniform(1, 9.5))
    neg = signed and rng.random() < 0.15
    dec = style["dec"]
    point = "." if lang == "en" else ","
    s = f"{v:,}".replace(",", style["sep"]) + (f"{point}{rng.randint(0, 99):02d}" if dec else "")
    if neg:
        s = f"({s})" if rng.random() < 0.5 else f"-{s}"
    return s


class TextSource:
    def __init__(self, text_dir: Path = TEXT_DIR):
        sent_file = text_dir / "kk_sentences.txt"
        if not sent_file.exists():
            raise FileNotFoundError(f"{sent_file} missing - run: python data_scripts/download_wikipedia.py")
        self.sentences = [s for s in sent_file.read_text(encoding="utf-8").splitlines() if s]
        self.words, self.word_weights = [], []
        vocab = text_dir / "kk_vocab.tsv"
        for line in vocab.read_text(encoding="utf-8").splitlines():
            w, c = line.split("\t")
            self.words.append(w)
            self.word_weights.append(int(c) ** 0.5)  # flatten the frequency curve -> more rare words
        names = text_dir / "kk_names.txt"
        self.names = [n for n in names.read_text(encoding="utf-8").splitlines() if n] if names.exists() else []
        # Russian / English sentences: optional, so a Kazakh-only run (and the probes) still work without them.
        self.foreign = {}
        for lang in ("ru", "en"):
            f = text_dir / f"{lang}_sentences.txt"
            if f.exists():
                self.foreign[lang] = [x for x in f.read_text(encoding="utf-8").splitlines() if x]

    def has(self, lang: str) -> bool:
        return lang == "kk" or bool(self.foreign.get(lang))

    # ---------------------------------------------------------------- building blocks
    def _natural(self, rng: random.Random, max_chars: int, sentences: list[str] | None = None) -> str:
        sentences = sentences or self.sentences
        out = ""
        for _ in range(8):
            s = rng.choice(sentences)
            cand = (out + " " + s).strip()
            if len(cand) > max_chars:
                if not out:  # single long sentence: cut at a word boundary
                    out = s[:max_chars].rsplit(" ", 1)[0] if " " in s[:max_chars] else s[:max_chars]
                break
            out = cand
            if len(out) > max_chars * 0.6 and rng.random() < 0.5:
                break
        return out

    def _misspell(self, text: str, rng: random.Random) -> str:
        p = rng.uniform(0.3, 1.0)
        out = "".join(KZ_TO_RU_LOOKALIKE[c] if c in KZ_TO_RU_LOOKALIKE and rng.random() < p else c for c in text)
        if out == text:  # make sure at least one letter changed
            idx = [i for i, c in enumerate(text) if c in KZ_TO_RU_LOOKALIKE]
            if idx:
                i = rng.choice(idx)
                out = text[:i] + KZ_TO_RU_LOOKALIKE[text[i]] + text[i + 1:]
        return out

    def made_up_word(self, rng: random.Random) -> str:
        n = rng.randint(3, 9)
        w = []
        for i in range(n):
            pool = KZ_LOWER if rng.random() < 0.45 else LOWER
            c = rng.choice(pool)
            if i and (c in VOWELS) == (w[-1] in VOWELS) and rng.random() < 0.5:  # roughly pronounceable
                c = rng.choice([x for x in LOWER if (x in VOWELS) != (w[-1] in VOWELS)])
            w.append(c)
        w = "".join(w)
        r = rng.random()
        return w.upper() if r < 0.1 else w.capitalize() if r < 0.3 else w

    def mutated_word(self, rng: random.Random) -> str:
        w = rng.choices(self.words, weights=self.word_weights)[0]
        idx = [i for i, c in enumerate(w.lower()) if c in CONFUSABLE]
        if not idx:
            return w
        i = rng.choice(idx)
        c = w[i]
        rep = rng.choice(CONFUSABLE[c.lower()])
        return w[:i] + (rep.upper() if c.isupper() else rep) + w[i + 1:]

    def _pseudo(self, rng: random.Random, max_chars: int) -> str:
        words, length = [], 0
        while True:
            r = rng.random()
            w = (self.made_up_word(rng) if r < 0.45 else self.mutated_word(rng) if r < 0.75
                 else rng.choices(self.words, weights=self.word_weights)[0])
            if length + len(w) + 1 > max_chars and words:
                break
            words.append(w)
            length += len(w) + 1
            if length > max_chars * 0.5 and rng.random() < 0.25:
                break
        if rng.random() < 0.3:
            words[-1] += rng.choice(".,;:")
        return " ".join(words)

    def person(self, rng: random.Random) -> str:
        first = rng.choice(FIRST + self.names[:2000]) if self.names else rng.choice(FIRST)
        sur = rng.choice(SURNAMES)
        female = rng.random() < 0.5
        if female and sur.endswith(("ов", "ев", "ин")):
            sur += "а"
        father = rng.choice(FIRST)
        if rng.random() < 0.6:
            pat = father + ("қызы" if female else "ұлы")
        else:
            base = father.rstrip("аы")
            pat = base + ("овна" if female else "ович")
        r = rng.random()
        if r < 0.15:
            return f"{sur.upper()} {first.upper()} {pat.upper()}"
        if r < 0.3:
            return f"{first[0]}. {sur}"
        return f"{sur} {first} {pat}"

    def entity(self, rng: random.Random) -> str:
        r = rng.random()
        d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1950, 2026)
        if r < 0.22:
            return self.person(rng)
        if r < 0.40:
            city, street = rng.choice(CITIES), rng.choice(STREETS)
            forms = [f"{rng.randint(10, 99):02d}00{rng.randint(10, 99)}, {city} қаласы, {street} көшесі, {rng.randint(1, 300)}",
                     f"{city} қ., {street} к-сі, {rng.randint(1, 200)}-үй, {rng.randint(1, 150)}-пәтер",
                     f"{city} облысы, {rng.choice(CITIES)} ауданы, {street} даңғылы {rng.randint(1, 99)}"]
            return rng.choice(forms)
        if r < 0.55:
            forms = [f"{d:02d}.{m:02d}.{y}", f"{d:02d}.{m:02d}.{y} ж.", f"{y} жылғы {d} {MONTHS[m - 1]}",
                     f"«{d:02d}» {MONTHS[m - 1]} {y} ж."]
            return rng.choice(forms)
        if r < 0.70:
            forms = [f"№ {rng.randint(10**9, 10**14 - 1)}", f"ЖСН: {rng.randint(10**11, 10**12 - 1)}",
                     f"Тел.: 8({rng.choice(['727', '7172', '7252', '701', '777', '705'])}) {rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(10, 99)}",
                     f"{rng.randint(1, 999)} {rng.randint(0, 999):03d} теңге", f"Тіркеу № {y}-{rng.randint(100, 9999)}"]
            return rng.choice(forms)
        if r < 0.85:
            return f"{rng.choice(FIELDS)}: {self.entity(rng) if rng.random() < 0.7 else self.mutated_word(rng)}"
        return rng.choice(PHRASES) + (f" · {rng.randint(1, 9999):04d}" if rng.random() < 0.3 else "")

    def _entities(self, rng: random.Random, max_chars: int) -> str:
        out = self.entity(rng)
        while rng.random() < 0.35:
            nxt = self.entity(rng)
            if len(out) + len(nxt) + 2 > max_chars:
                break
            out += rng.choice([", ", "; ", " — ", "  "]) + nxt
        return out[:max_chars]

    # ---------------------------------------------------------------- Russian / English details
    def person_l(self, rng: random.Random, lang: str) -> str:
        if lang == "kk":
            return self.person(rng)
        female = rng.random() < 0.5
        if rng.random() < 0.65:  # Kazakh name, written without Kazakh letters
            first = to_russian_spelling(rng.choice(FIRST + self.names[:2000]) if self.names else rng.choice(FIRST))
            sur = to_russian_spelling(rng.choice(SURNAMES))
            pat_base = to_russian_spelling(rng.choice(FIRST)).rstrip("аы") + "ов"
        else:
            first = rng.choice(RU_FIRST_F if female else RU_FIRST_M)
            sur, pat_base = rng.choice(RU_SURNAMES), rng.choice(RU_PATRONYMIC_BASES)
        if female and sur.endswith(("ов", "ев", "ин")):
            sur += "а"
        if lang == "en":
            first, sur = translit(first), translit(sur)
            return rng.choice([f"{first} {sur}", f"{sur.upper()} {first.upper()}", f"{first[0]}. {sur}", f"Mr. {sur}"
                               if not female else f"Ms. {sur}"])
        pat = pat_base + ("на" if female else "ич")
        r = rng.random()
        if r < 0.15:
            return f"{sur.upper()} {first.upper()} {pat.upper()}"
        if r < 0.35:
            return f"{sur} {first[0]}.{pat[0]}."
        return f"{sur} {first} {pat}"

    def org(self, rng: random.Random, lang: str) -> str:
        name = rng.choice(ORG_WORDS[lang])
        form = rng.choice(ORG_FORMS[lang])
        return f"{form} «{name}»" if lang != "en" else rng.choice([f"{name} {form}", f"{form} \"{name}\""])

    def entity_l(self, rng: random.Random, lang: str) -> str:
        if lang == "kk":
            return self.entity(rng)
        r = rng.random()
        d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1950, 2026)
        if r < 0.18:
            return self.person_l(rng, lang)
        if r < 0.32:
            if lang == "ru":
                city, street = rng.choice(RU_CITIES), rng.choice(RU_STREETS)
                return rng.choice([f"{rng.randint(10, 99):02d}00{rng.randint(10, 99)}, г. {city}, ул. {street}, д. {rng.randint(1, 300)}",
                                   f"г. {city}, пр. {street}, {rng.randint(1, 200)}, кв. {rng.randint(1, 150)}",
                                   f"Республика Казахстан, г. {city}, мкр. {rng.choice(['Самал', 'Аксай', 'Орбита', 'Жетысу'])}-{rng.randint(1, 5)}, д. {rng.randint(1, 99)}"])
            city, street = rng.choice(EN_CITIES), rng.choice(EN_STREETS)
            return rng.choice([f"{rng.randint(1, 300)} {street}, {city}, Kazakhstan",
                               f"{city} {rng.randint(10, 99):02d}00{rng.randint(10, 99)}, {street} {rng.randint(1, 99)}, office {rng.randint(1, 900)}"])
        if r < 0.45:
            if lang == "ru":
                return rng.choice([f"{d:02d}.{m:02d}.{y}", f"{d:02d}.{m:02d}.{y} г.", f"«{d:02d}» {RU_MONTHS[m - 1]} {y} г.",
                                   f"{d} {RU_MONTHS[m - 1]} {y} года", f"на {d:02d}.{m:02d}.{y} г."])
            return rng.choice([f"{d:02d}.{m:02d}.{y}", f"{d} {EN_MONTHS[m - 1]} {y}", f"{EN_MONTHS[m - 1]} {d}, {y}",
                               f"{y}-{m:02d}-{d:02d}"])
        if r < 0.66:  # identifiers and amounts: the digits that matter at work
            idn = f"{rng.randint(10**11, 10**12 - 1)}"
            cur = "тенге" if lang == "ru" else "KZT"
            amt = number(rng, lang, signed=False)
            forms = {"ru": [f"ИИН {idn}", f"БИН {idn}", f"ИИН/БИН: {idn}", f"ИИК {kz_iban(rng)}", f"IBAN: {kz_iban(rng)}",
                            f"{amt} {cur}", f"Сумма: {amt} тенге", f"{amt} тыс. тенге", f"{rng.randint(1, 999)},{rng.randint(0, 9)} млн. тенге",
                            f"№ {rng.randint(1, 99999)}", f"Тел.: +7 ({rng.choice(['727', '7172', '7252', '701', '777', '705'])}) "
                            f"{rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(10, 99)}", f"Кбе {rng.randint(10, 29)}",
                            f"КНП {rng.randint(100, 999)}"],
                     "en": [f"BIN {idn}", f"IIN {idn}", f"IBAN {kz_iban(rng)}", f"{cur} {amt}", f"Amount: {amt} {cur}",
                            f"USD {number(rng, 'en', signed=False)}", f"No. {rng.randint(1, 99999)}",
                            f"Tel.: +7 {rng.randint(700, 799)} {rng.randint(100, 999)} {rng.randint(1000, 9999)}"]}
            return rng.choice(forms[lang])
        if r < 0.75:
            return self.org(rng, lang)
        if r < 0.9:
            fields = RU_FIELDS if lang == "ru" else EN_FIELDS
            return f"{rng.choice(fields)}: {self.entity_l(rng, lang)}"
        return rng.choice(RU_PHRASES if lang == "ru" else EN_PHRASES)

    def _entities_l(self, rng: random.Random, lang: str, max_chars: int) -> str:
        out = self.entity_l(rng, lang)
        while rng.random() < 0.35:
            nxt = self.entity_l(rng, lang)
            if len(out) + len(nxt) + 2 > max_chars:
                break
            out += rng.choice([", ", "; ", " — "]) + nxt
        return out[:max_chars]

    # ---------------------------------------------------------------- page parts in any language
    def para(self, rng: random.Random, lang: str, max_chars: int, kk_modes=KK_MODES, kk_weights=None) -> str:
        """A paragraph of running text. Kazakh uses the training mix of modes; Russian/English are mostly prose."""
        if lang == "kk":
            return self.text(rng, rng.choices(kk_modes, weights=kk_weights)[0], max_chars)[0]
        if rng.random() < 0.15:
            return self._entities_l(rng, lang, max_chars)
        return self._natural(rng, max_chars, self.foreign[lang])

    def short(self, rng: random.Random, lang: str, lo: int = 12, hi: int = 60) -> str:
        """A short label (table row name, list item, contents entry): the start of a sentence, no final dot."""
        s = self.para(rng, lang, hi) if lang != "kk" else self._natural(rng, hi)
        words, out = s.split(), ""
        for w in words:
            if len(out) + len(w) + 1 > rng.randint(lo, hi) and out:
                break
            out = f"{out} {w}".strip()
        return out.rstrip(".,;:")

    def blank(self, rng: random.Random, lang: str) -> str:
        """A line with blanks to fill in by hand (signature, date). The pilot looped on these."""
        tpl = rng.choice(BLANKS[lang])
        while "{sign}" in tpl:
            tpl = tpl.replace("{sign}", rng.choice(SIGN_LABELS[lang]), 1)
        while "{u}" in tpl:
            tpl = tpl.replace("{u}", "_" * rng.randint(6, 30), 1)
        while "{s}" in tpl:
            tpl = tpl.replace("{s}", "_" * rng.randint(2, 4), 1)
        return tpl

    def page_number(self, rng: random.Random, lang: str) -> str:
        n = rng.randint(1, 300)
        return rng.choice(PAGE_NUMBER[lang]).format(n=n, t=n + rng.randint(0, 80))

    # ---------------------------------------------------------------- public API
    def text(self, rng: random.Random, mode: str, max_chars: int = 80) -> tuple[str, str | None]:
        """Returns (printed_text, correct_text_if_misspelled_else_None)."""
        if mode in ("ru", "en"):
            return self._natural(rng, max_chars, self.foreign[mode]), None
        if mode in ("ru_entities", "en_entities"):
            return self._entities_l(rng, mode[:2], max_chars), None
        if mode == "natural":
            return self._natural(rng, max_chars), None
        if mode == "misspelled":
            orig = self._natural(rng, max_chars)
            return self._misspell(orig, rng), orig
        if mode == "pseudo":
            return self._pseudo(rng, max_chars), None
        if mode == "entities":
            return self._entities(rng, max_chars), None
        raise ValueError(mode)
