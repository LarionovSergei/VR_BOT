from aiogram.fsm.state import State, StatesGroup

class UserInput(StatesGroup):
    waiting_for_ticker = State()
    waiting_for_amount = State()
