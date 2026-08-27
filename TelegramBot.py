import random
import os
import asyncio
import json
import re
import threading
from pathlib import Path

# Triton compiles CUDA helper modules on first generation. Visual Studio updates
# leave a versioned MSVC path behind, so discover the newest 64-bit compiler.
_msvc_root = Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC")
_msvc_compilers = sorted(_msvc_root.glob(r"*\bin\Hostx64\x64\cl.exe"), reverse=True)
if _msvc_compilers:
    os.environ["CC"] = str(_msvc_compilers[0])

from telegram import Update, Message, User, Bot, BotCommand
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


class SharedModelManager:
    """Load one base model and switch between multiple compatible LoRA adapters."""

    def __init__(self, adapters, max_seq_length=2048):
        if not adapters:
            raise ValueError("At least one adapter is required")

        self._lock = threading.RLock()
        self.adapter_names = {}
        self._validate_adapters(adapters)

        first_name, first_path = next(iter(adapters.items()))
        print(f"Loading shared base model through adapter: {first_path}")
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=first_path,
            max_seq_length=max_seq_length,
            load_in_4bit=True,
        )
        self.adapter_names[first_name] = "default"

        for persona_name, adapter_path in list(adapters.items())[1:]:
            adapter_name = self._adapter_name(persona_name)
            if adapter_name in self.adapter_names.values():
                raise ValueError(f"Duplicate normalized adapter name: {adapter_name}")
            print(f"Loading adapter '{adapter_name}': {adapter_path}")
            self.model.load_adapter(adapter_path, adapter_name=adapter_name)
            self.adapter_names[persona_name] = adapter_name

        FastLanguageModel.for_inference(self.model)
        self.model.eval()

    @staticmethod
    def _adapter_name(persona_name):
        name = re.sub(r"[^a-z0-9]+", "_", persona_name.lower()).strip("_")
        return name or "persona"

    @staticmethod
    def _validate_adapters(adapters):
        expected_base = None
        expected_targets = None
        for persona_name, adapter_path in adapters.items():
            config_path = Path(adapter_path) / "adapter_config.json"
            if not config_path.is_file():
                raise FileNotFoundError(f"Missing adapter config for {persona_name}: {config_path}")

            with config_path.open("r", encoding="utf-8") as config_file:
                config = json.load(config_file)

            base = config.get("base_model_name_or_path")
            targets = frozenset(config.get("target_modules", []))
            if expected_base is None:
                expected_base = base
                expected_targets = targets
            elif base != expected_base or targets != expected_targets:
                raise ValueError(
                    f"Adapter '{persona_name}' is incompatible with the shared model. "
                    f"Expected base={expected_base!r} and matching target modules."
                )

    def generate(self, persona_name, **generation_args):
        """Activate a persona and generate while preventing concurrent switches."""
        with self._lock:
            adapter_name = self.adapter_names[persona_name]
            self.model.set_adapter(adapter_name)
            return self.model.generate(**generation_args)

class BaseBot: # Deaf - cannot hear telegram messages but can send
    def __init__(self, TOKEN, BOT_USERNAME, MODEL_NAME, NAME, PERSONALITY, MODEL_MANAGER=None):
        # Env Variables
        self.TOKEN = TOKEN
        self.BOT_USERNAME = BOT_USERNAME.lstrip('@')
        self.user = User(
            id=0,
            first_name=NAME.split()[0],
            last_name=' '.join(NAME.split()[1:]) if len(NAME.split()) > 1 else '',
            is_bot=True,
        )
        self.personality = PERSONALITY
        self.model_manager = MODEL_MANAGER
        self.persona_name = NAME

        # Load Model
        if self.model_manager is None:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name = MODEL_NAME, # YOUR MODEL YOU USED FOR TRAINING
                max_seq_length = 2048,
                load_in_4bit = True,
            )
            FastLanguageModel.for_inference(self.model)
        else:
            self.model = self.model_manager.model
            self.tokenizer = self.model_manager.tokenizer

        self.default_temperature = TEMPERATURE
        self.default_top_p = TOP_P
        self.default_top_k = TOP_K
        self.default_self_reference = SELF_REFERENCE
        self._conversation_tasks = {}

        # Start Application
        self.app = Application.builder().token(self.TOKEN).build()
        self.TELEGRAM_BOT = self.app.bot
        self._register_private_handlers()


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

        model_inputs = self.tokenizer(tokenized_prompt, return_tensors = "pt").to("cuda")
        generation_args = dict(
            **model_inputs,
            max_new_tokens = 256, # Increase for longer outputs!
            do_sample = True, # Enable sampling
            temperature = context.chat_data.get("temperature", self.default_temperature),
            top_p = context.chat_data.get("top_p", self.default_top_p),
            top_k = context.chat_data.get("top_k", self.default_top_k)
        )
        if self.model_manager is None:
            output_tokens = self.model.generate(**generation_args)
        else:
            output_tokens = self.model_manager.generate(self.persona_name, **generation_args)

        new_tokens = output_tokens[0, model_inputs["input_ids"].shape[1]:]
        generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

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
        if "conversation_enabled" not in chat_data:
            chat_data["conversation_enabled"] = False

    async def clear(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        self.initialise_chat_data(context.chat_data)
        context.chat_data["messages"] = []
        await update.message.reply_text("Cleared recent messages")

    async def recent(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        self.initialise_chat_data(context.chat_data)
        recent_messages = self.format_recent_messages(
            context.chat_data["messages"],
            identify_bots=True,
        )
        await update.message.reply_text(f"Recent messages:\n{recent_messages}")

    async def error(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        print(f'Update {update} caused error {context.error}')

    async def generate_private(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Generate a short burst of replies using this bot's persona."""
        self.initialise_chat_data(context.chat_data)
        await self._generate_private_burst(update.effective_chat, context)

    async def _generate_private_burst(self, chat, context):
        """Generate and send 2-5 private messages without blocking Telegram updates."""
        iterations = random.randint(2, 5)

        for _ in range(iterations):
            formatted_text = self.format_recent_messages(context.chat_data["messages"])
            generated_text = await asyncio.to_thread(
                self.qwen_response,
                formatted_text,
                context,
            )
            generated_text = generated_text.split("assistant\n")[-1]

            if context.chat_data.get("self_reference"):
                bot_message = Message(
                    message_id=0,
                    date=datetime.now(),
                    chat=chat,
                    from_user=self.user,
                    text=generated_text,
                )
                context.chat_data["messages"].append((datetime.now(), bot_message))
                context.chat_data["messages"][:] = context.chat_data["messages"][-10:]

            await self.TELEGRAM_BOT.send_message(chat_id=chat.id, text=generated_text)

    async def conversation_private(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Toggle automatic private-chat bursts after ordinary user messages."""
        self.initialise_chat_data(context.chat_data)
        chat_id = update.effective_chat.id
        enabled = not context.chat_data.get("conversation_enabled", False)
        context.chat_data["conversation_enabled"] = enabled

        if not enabled:
            task = self._conversation_tasks.pop(chat_id, None)
            if task and not task.done():
                task.cancel()

        state = "enabled" if enabled else "disabled"
        await update.message.reply_text(f"Conversation mode {state}.")

    async def handle_private_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Retain recent private messages as context for this individual bot."""
        self.initialise_chat_data(context.chat_data)
        now = datetime.now()
        context.chat_data["messages"].append((now, update.message))
        cutoff = now - timedelta(minutes=5)
        context.chat_data["messages"][:] = [
            message for message in context.chat_data["messages"]
            if message[0] >= cutoff
        ][-10:]

        if context.chat_data.get("conversation_enabled"):
            chat_id = update.effective_chat.id
            current_task = self._conversation_tasks.get(chat_id)
            if current_task is None or current_task.done():
                task = asyncio.create_task(
                    self._generate_private_burst(update.effective_chat, context)
                )
                self._conversation_tasks[chat_id] = task
                task.add_done_callback(
                    lambda completed, cid=chat_id: self._conversation_tasks.pop(cid, None)
                    if self._conversation_tasks.get(cid) is completed else None
                )

    def _register_private_handlers(self):
        private = filters.ChatType.PRIVATE
        self.app.add_handler(CommandHandler('generate', self.generate_private, filters=private))
        self.app.add_handler(CommandHandler('config', self.config, filters=private))
        self.app.add_handler(CommandHandler('clear', self.clear, filters=private))
        self.app.add_handler(CommandHandler('recent', self.recent, filters=private))
        self.app.add_handler(CommandHandler('conversation', self.conversation_private, filters=private))
        self.app.add_handler(MessageHandler(private & filters.TEXT, self.handle_private_message))
        self.app.add_error_handler(self.error)


# Takes on the form of one of the bots, which also controls the other bots
# a MasterBot with no children is just a StandaloneBot
class MasterBot(BaseBot):
    def __init__(self, TOKEN, BOT_USERNAME, MODEL_NAME, NAME, PERSONALITY, BOTS, LOG_FILE_PATH, MODEL_MANAGER=None):
        print(f"LoG_FILE_PATH = {LOG_FILE_PATH}")
        super().__init__(TOKEN, BOT_USERNAME, MODEL_NAME, NAME, PERSONALITY, MODEL_MANAGER)
        self.BOTS = BOTS if BOTS is not None else [] # Array of BaseBot objects
        self.BOTS.append(self)
        self._register_handlers()
        self.log_file_path = LOG_FILE_PATH

    async def _set_master_commands(self):
        """Publish the master's command menu to Telegram."""
        await self.TELEGRAM_BOT.set_my_commands([
            BotCommand("generate", "Generate a burst of persona replies"),
            BotCommand("conversation", "Toggle continuous conversation mode"),
            BotCommand("clear", "Clear recent conversation context"),
            BotCommand("recent", "Show recent conversation context"),
            BotCommand("config", "Show or change generation settings"),
        ])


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
                generated_text = await asyncio.to_thread(
                    bot.qwen_response,
                    formatted_text,
                    context,
                )
                generated_text = generated_text.split("assistant\n")[-1]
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

    async def conversation_group(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Toggle a paced, self-sustaining conversation among configured bots."""
        self.initialise_chat_data(context.chat_data)
        chat_id = update.effective_chat.id
        enabled = not context.chat_data.get("conversation_enabled", False)
        context.chat_data["conversation_enabled"] = enabled
        state = "enabled" if enabled else "disabled"

        # Always acknowledge from the master before starting or cancelling work.
        await self.TELEGRAM_BOT.send_message(
            chat_id=chat_id,
            text=f"Conversation mode {state}.",
        )

        if enabled:
            task = asyncio.create_task(
                self._group_conversation_loop(update.effective_chat, context)
            )
            self._conversation_tasks[chat_id] = task
            task.add_done_callback(
                lambda completed, cid=chat_id: self._conversation_tasks.pop(cid, None)
                if self._conversation_tasks.get(cid) is completed else None
            )
        else:
            task = self._conversation_tasks.pop(chat_id, None)
            if task and not task.done():
                task.cancel()

    async def _group_conversation_loop(self, chat, context):
        """Generate paced bursts until conversation mode is toggled off."""
        try:
            while context.chat_data.get("conversation_enabled", False):
                for _ in range(random.randint(2, 5)):
                    if not context.chat_data.get("conversation_enabled", False):
                        return

                    bot = random.choice(self.BOTS)
                    formatted_text = bot.format_recent_messages(
                        context.chat_data["messages"]
                    )
                    generated_text = await asyncio.to_thread(
                        bot.qwen_response,
                        formatted_text,
                        context,
                    )
                    generated_text = generated_text.split("assistant\n")[-1]

                    message = Message(
                        message_id=0,
                        date=datetime.now(),
                        chat=chat,
                        from_user=bot.user,
                        text=generated_text,
                    )
                    context.chat_data["messages"].append((datetime.now(), message))
                    context.chat_data["messages"][:] = context.chat_data["messages"][-10:]
                    await bot.TELEGRAM_BOT.send_message(
                        chat_id=chat.id,
                        text=generated_text,
                    )
                    await asyncio.sleep(random.uniform(1.0, 3.0))

                await asyncio.sleep(random.uniform(8.0, 15.0))
        except asyncio.CancelledError:
            raise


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
        groups = filters.ChatType.GROUPS
        self.app.add_handler(CommandHandler('generate', self.generate, filters=groups))
        self.app.add_handler(CommandHandler('config', self.config, filters=groups))
        self.app.add_handler(CommandHandler('clear', self.clear, filters=groups))
        self.app.add_handler(CommandHandler('recent', self.recent, filters=groups))
        self.app.add_handler(CommandHandler('conversation', self.conversation_group, filters=groups))
        self.app.add_handler(MessageHandler(groups & filters.TEXT, self.handle_message))

    async def _run_all(self):
        applications = [bot.app for bot in self.BOTS]
        started = []
        try:
            for bot, application in zip(self.BOTS, applications):
                await application.initialize()
                if bot is self:
                    await self._set_master_commands()
                await application.start()
                await application.updater.start_polling()
                started.append(application)
                print(f"Polling @{bot.BOT_USERNAME.lstrip('@')} as {bot.user.first_name}")

            print(f'All bots active: waiting for /generate or /conversation')

            await asyncio.Event().wait()
        finally:
            for application in reversed(started):
                if application.updater.running:
                    await application.updater.stop()
                if application.running:
                    await application.stop()
                await application.shutdown()
    
    def run(self):
        print(f'Starting {len(self.BOTS)} bot polling loop(s)..')
        try:
            asyncio.run(self._run_all())
        except KeyboardInterrupt:
            print('Bots stopped.')
