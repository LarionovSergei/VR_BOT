import os
import logging
from datetime import datetime
import pandas as pd
from aiogram import Bot, Dispatcher, Router, F
from aiogram.types import Message, FSInputFile
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from dotenv import load_dotenv
from aiogram.types import Message, BufferedInputFile

from utils.data_loader import fetch_stock_data
from utils.visualizer import plot_forecast
from utils.strategy import calculate_profit, generate_forecast_dates
from models.model_selector import ModelSelector
from utils.logger import log_request

# Настройки
load_dotenv()
TOKEN = os.getenv("BOT_TOKEN")
if not TOKEN:
    raise ValueError("BOT_TOKEN не найден в .env")

logging.basicConfig(level=logging.INFO)
bot = Bot(token=TOKEN)
storage = MemoryStorage()
dp = Dispatcher(storage=storage)
router = Router()


# Машина состояний
class UserInput(StatesGroup):
    waiting_for_ticker = State()
    waiting_for_amount = State()


DISCLAIMER = (
    "\n\n⚠️ <b>Важно:</b> Этот бот создан в учебных целях. "
    "Прогнозы основаны на исторических данных и не являются финансовыми рекомендациями. "
    "Не используйте результаты для реальных инвестиций."
)


@router.message(Command("start"))
async def cmd_start(message: Message, state: FSMContext):
    await message.answer(
        "📈 Привет! Я бот для прогнозирования акций.\n\n"
        "Введите тикер компании (например, AAPL, TSLA):" + DISCLAIMER,
        parse_mode="HTML",
    )
    await state.set_state(UserInput.waiting_for_ticker)


@router.message(UserInput.waiting_for_ticker)
async def get_ticker(message: Message, state: FSMContext):
    ticker = message.text.strip().upper()
    if not ticker.replace(".", "").replace("-", "").isalpha() or len(ticker) > 10:
        await message.answer(
            "❌ Некорректный тикер. Используйте буквы/цифры (например: BRK.B, AAPL):"
        )
        return
    await state.update_data(ticker=ticker)
    await message.answer(
        f"Тикер: {ticker}\nВведите сумму для условной инвестиции (в USD, например: 1000):"
    )
    await state.set_state(UserInput.waiting_for_amount)


@router.message(UserInput.waiting_for_amount)
async def get_amount(message: Message, state: FSMContext):
    try:
        amount = float(message.text.strip())
        if amount <= 0 or amount > 1e9:
            raise ValueError
    except ValueError:
        await message.answer("❌ Введите положительное число (до 1 млрд):")
        return

    data = await state.get_data()
    ticker = data["ticker"]

    await message.answer(
        f"✅ Получено:\nТикер: {ticker}\nСумма: ${amount:,.2f}\n\n⏳ Анализирую данные..."
    )

    try:
        # Загрузка данных
        df = fetch_stock_data(ticker, period_days=730)
        current_price = df["Close"].iloc[-1]
        last_date = df.index[-1]

        # Выбор модели и прогноз
        selector = ModelSelector(forecast_days=30)
        best_model, model_name, metrics, forecast = selector.select_best(df["Close"])

        # Генерация дат прогноза
        forecast_dates = generate_forecast_dates(last_date, 30)

        # Расчёт стратегии
        strategy_result = calculate_profit(
            investment=amount,
            forecast=forecast,
            dates=forecast_dates,
            current_price=current_price,
        )

        # Построение графика
        buf = plot_forecast(
            df["Close"], forecast, ticker, days_history=90, forecast_days=30
        )
        photo_file = BufferedInputFile(
            buf.getvalue(), filename=f"{ticker}_forecast.png"
        )
        await message.answer_photo(
            photo=photo_file, caption="📊 История + прогноз на 30 дней"
        )

        # Изменение цены
        price_change_pct = ((forecast[-1] - current_price) / current_price) * 100
        change_emoji = "📈" if price_change_pct >= 0 else "📉"
        await message.answer(
            f"{change_emoji} Прогнозируемое изменение через 30 дней:\n"
            f"${current_price:.2f} → ${forecast[-1]:.2f} ({price_change_pct:+.2f}%)"
        )

        # Рекомендации
        rec_text = f"💡 {strategy_result['recommendation']}\n\n"
        if strategy_result["transactions"]:
            rec_text += "📋 Стратегия торговли:\n"
            for t in strategy_result["transactions"]:
                action = "🟢 КУПИТЬ" if t["action"] == "ПОКУПКА" else "🔴 ПРОДАТЬ"
                rec_text += f"{action} {t['date']} по ${t['price']:.2f}\n"
            rec_text += f"\n💰 Прибыль от ${amount:,.2f}: ${strategy_result['profit']:.2f} ({strategy_result['profit_pct']:+.2f}%)"
        else:
            rec_text += f"\n💰 Прибыль: $0.00 (0.00%)"

        await message.answer(rec_text)
        await message.answer(
            "🔄 Хотите попробовать другую акцию?\n"
            "→ Просто введите новый тикер (например, MSFT)\n"
            "→ Или нажмите /start для перезапуска" + DISCLAIMER,
            parse_mode="HTML",
        )
        # Логирование
        log_request(
            user_id=message.from_user.id,
            timestamp=datetime.now(),
            ticker=ticker,
            investment=amount,
            best_model=model_name,
            metric_name="MAPE",
            metric_value=metrics["mape"],
            profit=strategy_result["profit"],
        )

    except Exception as e:
        error_msg = f"Ошибка при обработке запроса:\n{str(e)[:300]}"
        await message.answer(error_msg)
        logging.error(f"Ошибка для {ticker}: {e}")

    await state.clear()


@router.message()
async def handle_unexpected_input(message: Message, state: FSMContext):
    current_state = await state.get_state()
    if current_state is None:
        # Пользователь вне сценария — возможно, хочет начать заново
        await message.answer(
            "❓ Не уверен, что вы хотите сделать.\n"
            "Пожалуйста, введите тикер (например, GOOGL) или нажмите /start."
            + DISCLAIMER,
            parse_mode="HTML",
        )
    else:
        # Находится в середине сценария — оставляем текущую логику
        # (обработка уже есть в waiting_for_ticker/waiting_for_amount)
        pass


async def main():
    dp.include_router(router)
    await dp.start_polling(bot)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
