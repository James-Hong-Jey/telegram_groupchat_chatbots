import random
import os
from telegram import Update, Message, User, Bot
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from datetime import datetime, timedelta
from unsloth import FastLanguageModel

# Default Values 
TEMPERATURE = 0.8
TOP_P = 0.97
TOP_K = 150
SELF_REFERENCE = True
current_date = datetime.now().strftime("%d%m%Y")
LOGGING_ENABLE = True
IGNORE_GROUPS = False
# LOG_FILE_PATH = os.getenv("LOG_FILE_PATH", f"./chat_logs/chat_log_{current_date}.txt")

class BaseBot: # Deaf - cannot hear telegram messages but can send
    def __init__(self, TOKEN, BOT_USERNAME, MODEL_NAME, NAME, PERSONALITY):
        # Env Variables
        self.TOKEN = TOKEN
        self.BOT_USERNAME = BOT_USERNAME
        self.user = User(
            id=0,
            first_name=NAME.split()[0],
            last_name=' '.join(NAME.split()[1:]) if len(NAME.split()) > 1 else '',
            is_bot=True,
        )
        self.personality = PERSONALITY

        # Load Model
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name = MODEL_NAME, # YOUR MODEL YOU USED FOR TRAINING
            max_seq_length = 2048,
            load_in_4bit = True,
        )

        self.default_temperature = TEMPERATURE
        self.default_top_p = TOP_P
        self.default_top_k = TOP_K
        self.default_self_reference = SELF_REFERENCE

        # Start Application
        self.app = Application.builder().token(self.TOKEN).build()
        self.TELEGRAM_BOT = self.app.bot


    ###### Helper Functions #####
    def format_recent_messages(self, messages, identify_bots=False):
        # Format like 
        # Elon Musk: Hello\n
        # Trump: How are you?\n

        formatted_messages = []
        for msg in messages:
            # formatted_messages.append(f"{msg[1].from_user.first_name} {msg[1].from_user.last_name}: {msg[1].text}\n")
            first_name = msg[1].from_user.first_name if msg[1].from_user.first_name is not None else self.user.first_name
            last_name = msg[1].from_user.last_name if msg[1].from_user.last_name is not None else self.user.last_name
            is_bot_message = "(bot) " if identify_bots and msg[1].from_user.is_bot else ""
            formatted_messages.append(f"{is_bot_message}{first_name} {last_name}: {msg[1].text}\n")
            # print(formatted_messages)
        return ''.join(formatted_messages)
    
    async def send_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE, message):
        # await context.bot.send_message(
        await self.TELEGRAM_BOT.send_message(
            chat_id=update.message.chat_id,
            text=message
        )

    
    ###### Main Function #####
    def qwen_response(self, formatted_messages, context: ContextTypes.DEFAULT_TYPE):
        # Generate a response based on recent messages

        # personality = "You are funny and thoughtful. You like to express political opinions and sometimes lightly tease your friends."
        personality = self.personality
        system_prompt = f"""
        {personality}
        You respond naturally and humorously, like a real human—not a bot. Your answer should be thoughtful, witty and funny. Preferably longer than 9 words
        The "user" provides the most recent group chat conversation. Now you can respond as if you are {self.user.first_name} replying to them.
        ---
        Your reply:
        """

        # If the previous response was exceptionally witty and funny your answer will simply be "good"

        prompt = [
            {"role": "system", "content": f"{system_prompt}"},
            {"role": "user", "content": f"{formatted_messages}"}
        ]

        tokenized_prompt = self.tokenizer.apply_chat_template(
            prompt,
            tokenize = False,
            add_generation_prompt = True,
            enable_thinking = True
        )

        output_tokens = self.model.generate(
            **self.tokenizer(tokenized_prompt, return_tensors = "pt").to("cuda"),
            max_new_tokens = 256, # Increase for longer outputs!
            do_sample = True, # Enable sampling
            temperature = context.chat_data.get("temperature", self.default_temperature),
            top_p = context.chat_data.get("top_p", self.default_top_p),
            top_k = context.chat_data.get("top_k", self.default_top_k)
        )

        generated_text = self.tokenizer.decode(output_tokens[0], skip_special_tokens=True, skip_prompt=True).strip()

        return generated_text

    # TODO - make this only accessible through the masterbot
    async def config (self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        # Need to tag or PM bot to edit config
        chat_type = update.message.chat.type 
        chat_text = update.message.text or ""
        if chat_type in ["group", "supergroup"] and f"@{self.BOT_USERNAME}"not in chat_text:
            return


        if len(context.args) == 0:
            temp = context.chat_data.get("temperature", self.default_temperature)
            top_p = context.chat_data.get("top_p", self.default_top_p)
            top_k = context.chat_data.get("top_k", self.default_top_k)
            self_reference = context.chat_data.get("self_reference", self.default_self_reference)

            await update.message.reply_text(f"Current Config:\n- Temperature: {temp}\n- Top P: {top_p}\n- Top K: {top_k}\n- Self Reference: {self_reference}\n\nYou can change these values in the code.")
            return

        param, value_str = context.args[0].lower(), context.args[1]

        if param == "temp":
            try:
                value = float(value_str)
                if 0.0 <= value <= 2.0:
                    context.chat_data["temperature"] = value
                    await update.message.reply_text(f"Temperature set to {value}")
                else:
                    await update.message.reply_text("Temperature must be between 0.0 and 2.0")
            except ValueError:
                await update.message.reply_text("Invalid number for temperature")
        elif param == "top_p":
            try:
                value = float(value_str)
                if 0.0 <= value <= 1.0:
                    context.chat_data["top_p"] = value
                    await update.message.reply_text(f"top_p set to {value}")
                else:
                    await update.message.reply_text("top_p must be between 0.0 and 1.0")
            except ValueError:
                await update.message.reply_text("Invalid number for top_p")
        elif param == "top_k":
            try:
                value = int(value_str)
                if 0 <= value <= 50000:
                    context.chat_data["top_k"] = value
                    await update.message.reply_text(f"top_k set to {value}")
                else:
                    await update.message.reply_text("top_k must be between 0 and 50000")
            except ValueError:
                await update.message.reply_text("Invalid number for top_k")
        elif param == "self_reference":
            try:
                value = value_str.lower() == "true"
                context.chat_data["self_reference"] = value
                await update.message.reply_text(f"self_reference set to {value}")
            except ValueError:
                await update.message.reply_text("Invalid value for self_reference: true or false")
        else:
            await update.message.reply_text(f"Unknown parameter '{param}'. Supported: temp")
        
    def initialise_chat_data(self, chat_data):
        if "messages" not in chat_data:
            chat_data["messages"] = []
        if "temperature" not in chat_data:
            chat_data["temperature"] = self.default_temperature
        if "top_p" not in chat_data:
            chat_data["top_p"] = self.default_top_p
        if "top_k" not in chat_data:
            chat_data["top_k"] = self.default_top_k
        if "self_reference" not in chat_data:
            chat_data["self_reference"] = self.default_self_reference

    async def error(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        print(f'Update {update} caused error {context.error}')


# Takes on the form of one of the bots, which also controls the other bots
# a MasterBot with no children is just a StandaloneBot
class MasterBot(BaseBot):
    def __init__(self, TOKEN, BOT_USERNAME, MODEL_NAME, NAME, PERSONALITY, BOTS, LOG_FILE_PATH):
        print(f"LoG_FILE_PATH = {LOG_FILE_PATH}")
        super().__init__(TOKEN, BOT_USERNAME, MODEL_NAME, NAME, PERSONALITY)
        self.BOTS = BOTS if BOTS is not None else [] # Array of BaseBot objects
        self.BOTS.append(self)
        self._register_handlers()
        self.log_file_path = LOG_FILE_PATH


    async def generate (self, update: Update, context: ContextTypes.DEFAULT_TYPE):

        num_people = random.randint(1, len(self.BOTS))
        for i in range(num_people):
            bot = random.choice(self.BOTS)
            bot.initialise_chat_data(context.chat_data)
        
            iterations = random.randint(2, 5)
            for i in range(int(iterations)): 
                messages = context.chat_data.get("messages", [])
                formatted_text = bot.format_recent_messages(messages)
                print("RECENT MESSAGES:\n", formatted_text)
                generated_text = bot.qwen_response(formatted_text, context).split("assistant\n")[-1]
                print("GENERATED MESSAGE:\n", generated_text)
                message = Message(
                    message_id=0,
                    date=datetime.now(),
                    chat=update.message.chat,
                    from_user=bot.user,
                    # text=generated_text.split(":")[1].strip()
                    text=generated_text
                )
                # await update.message.reply_text(generated_text)
                if context.chat_data.get("self_reference"):
                    context.chat_data["messages"].append((datetime.now(), message))
                
                await bot.send_message(update, context, generated_text)


    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        
        # Establish chat context
        chat_data = context.chat_data
        self.initialise_chat_data(chat_data)

        message_type: str = update.message.chat.type
        text: str = update.message.text

        # Ignore messages from groups or supergroups
        if IGNORE_GROUPS and message_type in {"group", "supergroup"}:
            return

        # Add recent (5 mins) messages to list
        now = datetime.now()
        chat_data["messages"].append((now, update.message))
        cutoff = now - timedelta(minutes=5)
        chat_data["messages"][:] = [msg for msg in chat_data["messages"] if msg[0] >= cutoff]
        chat_data["messages"][:] = chat_data["messages"][-10:] # Cut off to last 10 messages

        if LOGGING_ENABLE:
            self._log_message(update.message)

        print(f'User ({update.message.from_user.first_name}) in ({message_type}): "{text}"')

    async def clear (self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        context.chat_data["messages"] = []
        await update.message.reply_text(f"Cleared recent messages")
        return

    async def recent (self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text(f"Recent messages:\n" + self.format_recent_messages(context.chat_data.get("messages", []), identify_bots=True))
        return

    def _log_message(self, message: Message):
        """Logs a single message to a file in a readable format."""
        
        # Get user/bot name
        if message.from_user:
            sender_name = f"{message.from_user.first_name} {message.from_user.last_name or ''}".strip()
        else:
            # Fallback for system messages or messages without a clear 'from_user'
            sender_name = "System/Unknown"
            
        # Format the log line
        timestamp = message.date.strftime("%Y-%m-%d %H:%M:%S")
        log_line = f"[{timestamp}] {sender_name} ({message.chat.type} ID: {message.chat.id}): {message.text}\n"
        
        try:
            with open(self.log_file_path, "a", encoding="utf-8") as f:
                f.write(log_line)
        except Exception as e:
            # Optional: Add error handling for file write issues
            print(f"Error writing to log file: {e}")

    def _register_handlers(self):
        self.app.add_handler(CommandHandler('generate', self.generate))
        self.app.add_handler(CommandHandler('config', self.config))
        self.app.add_handler(CommandHandler('clear', self.clear))
        self.app.add_handler(CommandHandler('recent', self.recent))
        self.app.add_handler(MessageHandler(filters.TEXT, self.handle_message))
        self.app.add_error_handler(self.error)
    
    def run(self):
        print(f'Starting {self.user.first_name} Bot..')
        print('Polling..')
        self.app.run_polling(poll_interval=1)