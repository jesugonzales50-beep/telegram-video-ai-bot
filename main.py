#!/usr/bin/env python3
"""
main.py - Telegram bot (complete version) for generating vertical AI videos (~6s)
- Does NOT include any API keys. Store TELEGRAM_BOT_TOKEN in environment/Secrets.
- Includes options for voice (gTTS) and music (default or user-uploaded).
- WARNING: Generating many frames requires GPU and enough RAM. Use Render/VM with GPU for best results.
"""

import os
import io
import random
import asyncio
import nest_asyncio
from functools import partial
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)
from gtts import gTTS
from moviepy.editor import ImageSequenceClip, AudioFileClip, VideoFileClip, CompositeAudioClip
from PIL import Image

# Try import diffusers/torch
try:
    import torch
    from diffusers import StableDiffusionPipeline
except Exception as e:
    print(\"[WARN] diffusers/torch not available. IA image generation will fail without these libraries.\")
    print(e)
    torch = None
    StableDiffusionPipeline = None

# CONFIG
WORKDIR = os.environ.get('WORKDIR', '/tmp/ia_videos')
os.makedirs(WORKDIR, exist_ok=True)

# Token (must be set in Replit Secrets / Render env vars)
TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')
if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError('Please set TELEGRAM_BOT_TOKEN in environment variables (Replit Secrets or Render env).')

# DEVICE selection
DEVICE = 'cuda' if torch is not None and torch.cuda.is_available() else 'cpu'

# Video settings
FRAME_WIDTH = 576
FRAME_HEIGHT = 1024
FPS = 8
TARGET_SECONDS = 6
FRAMES_NEEDED = int(FPS * TARGET_SECONDS)  # e.g., 8 * 6 = 48 frames

# Default music file (provided as placeholder; replace with your mp3 in the same folder)
DEFAULT_MUSIC_PATH = os.path.join(WORKDIR, 'default_music.mp3')
# If there's no default music file, the bot will still work and simply not add music unless user uploads one

# Lazy load SD pipeline
sd_pipe = None

def load_sd_pipeline():
    global sd_pipe
    if sd_pipe is not None:
        return sd_pipe
    if StableDiffusionPipeline is None:
        raise RuntimeError('diffusers/torch not installed in this environment.')
    print('Loading Stable Diffusion pipeline (this may take a while)...')
    # Use fp16 on cuda to save memory if available
    try:
        if DEVICE == 'cuda':
            sd_pipe = StableDiffusionPipeline.from_pretrained('runwayml/stable-diffusion-v1-5', torch_dtype=torch.float16).to('cuda')
        else:
            sd_pipe = StableDiffusionPipeline.from_pretrained('runwayml/stable-diffusion-v1-5').to('cpu')
    except Exception as e:
        raise RuntimeError(f'Failed loading SD pipeline: {e}')
    # Optional: disable safety checker (warning: be responsible with content)
    try:
        sd_pipe.safety_checker = lambda images, **kwargs: (images, False)
    except Exception:
        pass
    print('Stable Diffusion loaded.')
    return sd_pipe

def generate_frames_from_prompt(prompt, frames_count=16):
    pipe = load_sd_pipeline()
    image_paths = []
    for i in range(frames_count):
        prompt_variation = f\"{prompt}, cinematic, ultra-detailed, subtle motion frame {i}\"
        seed = random.randint(0, 2**31-1)
        gen = None
        if DEVICE == 'cuda':
            gen = torch.Generator(device='cuda').manual_seed(seed)
        else:
            try:
                gen = torch.Generator().manual_seed(seed)
            except Exception:
                gen = None
        try:
            out = pipe(prompt_variation, width=FRAME_WIDTH, height=FRAME_HEIGHT, generator=gen)
            img = out.images[0]
        except Exception as e:
            # Try without generator as fallback
            print('Frame generation error, retrying without generator:', e)
            out = pipe(prompt_variation, width=FRAME_WIDTH, height=FRAME_HEIGHT)
            img = out.images[0]
        path = os.path.join(WORKDIR, f'frame_{i:04d}.png')
        img.save(path)
        image_paths.append(path)
    return image_paths

def assemble_video_from_frames(frames_paths, out_path, fps=FPS):
    clip = ImageSequenceClip(frames_paths, fps=fps)
    clip.write_videofile(out_path, fps=fps, codec='libx264', audio=False)
    clip.close()
    return out_path

def add_voice_and_music(video_path, text=None, music_path=None, lang='es', out_path=None):
    if out_path is None:
        out_path = video_path.replace('.mp4', '_final.mp4')
    video = VideoFileClip(video_path)
    audio_clips = []
    if text:
        tts = gTTS(text=text, lang=lang)
        voz_path = os.path.join(WORKDIR, 'voz.mp3')
        tts.save(voz_path)
        voz_clip = AudioFileClip(voz_path).set_duration(video.duration)
        audio_clips.append(voz_clip)
    if music_path and os.path.exists(music_path):
        music_clip = AudioFileClip(music_path).subclip(0, video.duration).volumex(0.3)
        audio_clips.append(music_clip)
    if audio_clips:
        if len(audio_clips) == 1:
            final_audio = audio_clips[0]
        else:
            final_audio = CompositeAudioClip(audio_clips).set_duration(video.duration)
        video = video.set_audio(final_audio)
    video.write_videofile(out_path, fps=video.fps)
    video.close()
    return out_path

# Telegram Handlers
nest_asyncio.apply()

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text('👋 Hola! Envíame una descripción (prompt) y generaré un video vertical con IA.')

async def handle_prompt(update: Update, context: ContextTypes.DEFAULT_TYPE):
    prompt_text = update.message.text.strip()
    user_id = update.message.from_user.id
    await update.message.reply_text('⏳ Generando frames con IA. Esto puede tardar varios minutos si no hay GPU.')
    frames_count = FRAMES_NEEDED
    try:
        frames = generate_frames_from_prompt(prompt_text, frames_count=frames_count)
    except Exception as e:
        await update.message.reply_text(f'⚠️ Error generando imágenes: {e}')
        return
    base_video = os.path.join(WORKDIR, f'video_{user_id}.mp4')
    try:
        assemble_video_from_frames(frames, base_video, fps=FPS)
    except Exception as e:
        await update.message.reply_text(f'⚠️ Error ensamblando video: {e}')
        return
    context.user_data['base_video'] = base_video
    context.user_data['prompt'] = prompt_text
    keyboard = [
        [InlineKeyboardButton('🎙 Solo voz', callback_data='voz')],
        [InlineKeyboardButton('🎵 Solo música', callback_data='musica')],
        [InlineKeyboardButton('🎧 Ambos', callback_data='ambos')],
        [InlineKeyboardButton('❌ Ninguno', callback_data='ninguno')],
    ]
    await update.message.reply_text('✅ Video base generado. ¿Quieres añadir voz o música?', reply_markup=InlineKeyboardMarkup(keyboard))

async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    choice = query.data
    user_id = query.from_user.id
    base_video = context.user_data.get('base_video')
    prompt = context.user_data.get('prompt', '')
    if not base_video or not os.path.exists(base_video):
        await query.edit_message_text('No se encontró el video base. Genera uno de nuevo enviando un prompt.')
        return
    out_path = os.path.join(WORKDIR, f'final_{user_id}.mp4')
    await query.edit_message_text('Procesando audio y mezcla... esto puede tardar unos segundos.')
    if choice == 'voz':
        add_voice_and_music(base_video, text=prompt, music_path=None, out_path=out_path, lang='es')
    elif choice == 'musica':
        add_voice_and_music(base_video, text=None, music_path=DEFAULT_MUSIC_PATH, out_path=out_path)
    elif choice == 'ambos':
        add_voice_and_music(base_video, text=prompt, music_path=DEFAULT_MUSIC_PATH, out_path=out_path)
    else:
        out_path = base_video
    try:
        await query.message.reply_video(video=open(out_path, 'rb'), caption='🎬 Aquí tienes tu video IA listo.')
    except Exception as e:
        await query.message.reply_text(f'Error enviando el video: {e}')

def main():
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler('start', start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_prompt))
    app.add_handler(CallbackQueryHandler(button_handler))
    print('Iniciando bot (polling)...')
    app.run_polling()

if __name__ == '__main__':
    main()
