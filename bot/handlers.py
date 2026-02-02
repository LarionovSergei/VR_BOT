import logging
import asyncio
from datetime import datetime
from aiogram import Router, F, Bot
from aiogram.types import Message, CallbackQuery, BufferedInputFile
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext

from bot.states import UserInput
from bot.keyboards import get_main_keyboard, get_restart_keyboard
from utils.data_loader import fetch_stock_data
from utils.visualizer import plot_forecast
from utils.strategy import calculate_profit, generate_forecast_dates
from models.model_selector import ModelSelector
from utils.logger import log_request

router = Router()

DISCLAIMER = (
    "\n\n⚠️ <b>Важно:</b> Этот бот создан в учебных целях. "
    "Прогнозы основаны на исторических данных и не являются финансовыми рекомендациями."
)


@router.message(Command("start"))
async def cmd_start(message: Message, state: FSMContext):
    await state.clear()
    await message.answer(
        "👋 <b>Привет! Я бот-аналитик акций.</b>\n\n"
        "Я умею:\n"
        "📈 Загружать котировки c Yahoo Finance\n"
        "🧠 Обучать ансамбль моделей (LSTM, Prophet, Random Forest)\n"
        "🔮 Строить прогноз на 30 дней\n"
        "💰 Давать инвестиционные советы\n\n"
        "Нажмите кнопку ниже или введите /predict, чтобы начать.",
        reply_markup=get_main_keyboard(),
        parse_mode="HTML"
    )

@router.message(F.text == "ℹ️ Помощь")
@router.message(Command("help"))
async def cmd_help(message: Message):
    await message.answer(
        "📚 <b>Справка:</b>\n\n"
        "1. Введите тикер (например, <code>AAPL</code>, <code>BTC-USD</code>).\n"
        "2. Укажите сумму инвестиций (виртуально).\n"
        "3. Получите прогноз и расчет прибыли.\n\n"
        "Используемые модели:\n"
        "• <b>Prophet</b> (Facebook) - ловит сезонность.\n"
        "• <b>LSTM</b> (Нейросеть) - ищет сложные паттерны.\n"
        "• <b>Random Forest</b> - классический ML.\n\n"
        "<i>Выбирается лучшая модель автоматически.</i>",
        parse_mode="HTML"
    )

@router.message(F.text == "📈 Начать прогноз")
@router.message(Command("predict"))
async def start_predict(message: Message, state: FSMContext):
    await message.answer(
        "Введите тикер компании (например, <b>AAPL</b>, <b>TSLA</b>, <b>SBER.ME</b>):",
        parse_mode="HTML"
    )
    await state.set_state(UserInput.waiting_for_ticker)

@router.message(UserInput.waiting_for_ticker)
async def get_ticker(message: Message, state: FSMContext):
    ticker = message.text.strip().upper()
    # Простая валидация
    if len(ticker) > 15 or not ticker.replace(".", "").replace("-", "").isalnum():
        await message.answer("❌ <b>Некорректный формат.</b> Попробуйте еще раз (например: USDRUB=X):", parse_mode="HTML")
        return
    
    await state.update_data(ticker=ticker)
    await message.answer(
        f"Тикер: <b>{ticker}</b>\nТеперь введите сумму для инвестиции (USD):",
        parse_mode="HTML"
    )
    await state.set_state(UserInput.waiting_for_amount)

@router.message(UserInput.waiting_for_amount)
async def get_amount(message: Message, state: FSMContext):
    try:
        amount_txt = message.text.strip().replace(",", ".")
        amount = float(amount_txt)
        if amount <= 0:
            raise ValueError
    except ValueError:
        await message.answer("❌ Введите положительное число.")
        return

    data = await state.get_data()
    ticker = data["ticker"]
    
    # Статус-сообщение
    status_msg = await message.answer(f"⏳ <b>Начинаю анализ {ticker}...</b>\n1️⃣ Загрузка данных...", parse_mode="HTML")

    try:
        # 1. Загрузка
        df = fetch_stock_data(ticker, period_days=730)
        current_price = df["Close"].iloc[-1]
        last_date = df.index[-1]
        
        await status_msg.edit_text(
            f"⏳ <b>Начинаю анализ {ticker}...</b>\n"
            f"✅ Данные загружены (${current_price:.2f})\n"
            f"2️⃣ Обучение моделей (это может занять время)...",
            parse_mode="HTML"
        )

        # 2. Обучение и выбор
        selector = ModelSelector(forecast_days=30)
        # Запускаем в treadpool, чтобы не блокировать бота (хотя aiogram асинхронный, обучение синхронное)
        # Для простоты пока так, в идеале loop.run_in_executor
        loop = asyncio.get_event_loop()
        best_model, model_name, metrics, forecast = await loop.run_in_executor(
            None, selector.select_best, df["Close"]
        )

        await status_msg.edit_text(
            f"⏳ <b>Начинаю анализ {ticker}...</b>\n"
            f"✅ Данные загружены\n"
            f"✅ Модели обучены (Лучшая: {model_name})\n"
            f"3️⃣ Генерация отчета...",
            parse_mode="HTML"
        )

        # 3. Расчеты и графика
        forecast_dates = generate_forecast_dates(last_date, 30)
        strategy_result = calculate_profit(
            investment=amount,
            forecast=forecast,
            dates=forecast_dates,
            current_price=current_price,
        )

        buf = plot_forecast(
            df["Close"], forecast, ticker, days_history=90, forecast_days=30
        )
        photo_file = BufferedInputFile(
            buf.getvalue(), filename=f"{ticker}_forecast.png"
        )

        # Удаляем статусное сообщение
        await status_msg.delete()

        # Результаты
        price_change_pct = ((forecast[-1] - current_price) / current_price) * 100
        change_emoji = "📈" if price_change_pct >= 0 else "📉"
        
        caption = (
            f"📊 <b>Прогноз для {ticker} на 30 дней</b>\n\n"
            f"🏆 <b>Модель:</b> {model_name} (MAPE: {metrics['mape']:.2f}%)\n"
            f"{change_emoji} <b>Ожидаемая цена:</b> ${forecast[-1]:.2f} ({price_change_pct:+.2f}%)\n"
            f"💰 <b>Потенциальная прибыль:</b> ${strategy_result['profit']:.2f} ({strategy_result['profit_pct']:+.2f}%)"
            + DISCLAIMER
        )

        await message.answer_photo(
            photo=photo_file, 
            caption=caption,
            parse_mode="HTML"
        )

        # Рекомендации текстом
        rec_text = f"💡 <b>Рекомендация:</b> {strategy_result['recommendation']}\n\n"
        if strategy_result["transactions"]:
            rec_text += "📋 <b>План действий:</b>\n"
            for t in strategy_result["transactions"]:
                action = "🟢 ПОКУПКА" if t["action"] == "ПОКУПКА" else "🔴 ПРОДАЖА"
                rec_text += f"{action}: {t['date']} по <b>${t['price']:.2f}</b>\n"
        
        await message.answer(
            rec_text, 
            parse_mode="HTML",
            reply_markup=get_restart_keyboard()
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
        await status_msg.edit_text(
            f"❌ <b>Произошла ошибка:</b>\n<code>{str(e)[:200]}</code>\n\n"
            "Попробуйте другой тикер.",
            parse_mode="HTML"
        )
        logging.error(f"Error for {ticker}: {e}")
    
    await state.clear()

@router.callback_query(F.data == "restart")
async def cb_restart(callback: CallbackQuery, state: FSMContext):
    await callback.message.answer("Введите тикер (например, BTC-USD):")
    await state.set_state(UserInput.waiting_for_ticker)
    await callback.answer()

@router.message()
async def handle_unknown(message: Message):
    await message.answer("Не понял команду. Используйте меню 👇", reply_markup=get_main_keyboard())
