from aiogram.types import ReplyKeyboardMarkup, KeyboardButton, InlineKeyboardMarkup, InlineKeyboardButton

def get_main_keyboard() -> ReplyKeyboardMarkup:
    """Главная клавиатура (обычная)."""
    kb = [
        [KeyboardButton(text="📈 Начать прогноз")],
        [KeyboardButton(text="ℹ️ Помощь")]
    ]
    return ReplyKeyboardMarkup(keyboard=kb, resize_keyboard=True)

def get_restart_keyboard() -> InlineKeyboardMarkup:
    """Кнопка перезапуска (инлайн)."""
    kb = [
        [InlineKeyboardButton(text="🔄 Другая акция", callback_data="restart")]
    ]
    return InlineKeyboardMarkup(inline_keyboard=kb)
