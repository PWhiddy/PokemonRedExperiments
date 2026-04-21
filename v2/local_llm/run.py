import ollama
import base64
import time
from io import BytesIO
from pyboy import PyBoy
from pyboy.utils import WindowEvent

BUTTONS = {
    "up":     (WindowEvent.PRESS_ARROW_UP,    WindowEvent.RELEASE_ARROW_UP),
    "down":   (WindowEvent.PRESS_ARROW_DOWN,  WindowEvent.RELEASE_ARROW_DOWN),
    "left":   (WindowEvent.PRESS_ARROW_LEFT,  WindowEvent.RELEASE_ARROW_LEFT),
    "right":  (WindowEvent.PRESS_ARROW_RIGHT, WindowEvent.RELEASE_ARROW_RIGHT),
    "a":      (WindowEvent.PRESS_BUTTON_A,    WindowEvent.RELEASE_BUTTON_A),
    "b":      (WindowEvent.PRESS_BUTTON_B,    WindowEvent.RELEASE_BUTTON_B),
    "start":  (WindowEvent.PRESS_BUTTON_START,  WindowEvent.RELEASE_BUTTON_START),
    "select": (WindowEvent.PRESS_BUTTON_SELECT, WindowEvent.RELEASE_BUTTON_SELECT),
}

def frame_to_base64(pyboy):
    buf = BytesIO()
    pyboy.screen.image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def press_button(pyboy, button, hold_frames=10):
    """Press and release a button, ticking frames in between."""
    press, release = BUTTONS[button]
    pyboy.send_input(press)
    for _ in range(hold_frames):
        pyboy.tick()
    pyboy.send_input(release)
    for _ in range(5):
        pyboy.tick()

def ask_model_for_action(pyboy, conversation_history, model="qwen3.5:27b"):
    image_b64 = frame_to_base64(pyboy)

    system_prompt = """You are an AI playing a GameBoy game.
Look at the screen and decide the next sequence of buttons to press (up to 8).
Valid buttons: up, down, left, right, a, b, start, select
Respond with JSON only, no markdown:
{"buttons": ["up", "up", "a"], "reason": "walk north and interact"}
The "buttons" array must have between 1 and 8 entries."""

    messages = [{"role": "system", "content": system_prompt}]
    messages += conversation_history
    messages.append({
        "role": "user",
        "content": "What buttons should be pressed next?",
        "images": [image_b64],
    })

    stream = ollama.chat(model=model, options={"num_ctx": 32768}, messages=messages, think=False, stream=True)
    reply = ""
    in_thinking = False
    for chunk in stream:
        if chunk.message.thinking:
            if not in_thinking:
                in_thinking = True
                print("\033[90mThinking:\033[0m", flush=True)
            print(f"\033[90m{chunk.message.thinking}\033[0m", end="", flush=True)
        elif chunk.message.content:
            if in_thinking:
                in_thinking = False
                print("\n")  # newline after thinking block ends
            print(chunk.message.content, end="", flush=True)
            reply += chunk.message.content

    print()
    return reply


def parse_buttons(response_text):
    """Extract button sequence from model JSON response."""
    import json, re
    try:
        clean = re.sub(r"```.*?```", "", response_text, flags=re.DOTALL).strip()
        data = json.loads(clean)
        buttons = data.get("buttons", [])
        reason = data.get("reason", "")

        # Validate and clamp to 8, filter out any invalid button names
        buttons = [b for b in buttons if b in BUTTONS][:8]

        if not buttons:
            return ["a"], "fallback — no valid buttons found"
        return buttons, reason
    except Exception:
        # Fallback: scrape any valid button names mentioned in order
        found = [btn for btn in BUTTONS if btn in response_text.lower()]
        return (found[:8] if found else ["a"]), "fallback"


# --- Main loop ---
pyboy = PyBoy("../../PokemonRed.gb", window="SDL2")

with open("../updated_pyboy_init.state", "rb") as f:
    pyboy.load_state(f)

# Boot up
for _ in range(10):
    pyboy.tick()

conversation_history = []
MAX_HISTORY = 10

try:
    while True:
        response_text = ask_model_for_action(pyboy, conversation_history)
        buttons, reason = parse_buttons(response_text)

        print(f"Model → {buttons}  reason: {reason}")

        conversation_history.append({
            "role": "user", "content": "What buttons should be pressed next?"
        })
        conversation_history.append({
            "role": "assistant", "content": response_text
        })

        if len(conversation_history) > MAX_HISTORY * 2:
            conversation_history = conversation_history[-(MAX_HISTORY * 2):]

        # Execute each button in the sequence
        for i, button in enumerate(buttons):
            print(f"  [{i+1}/{len(buttons)}] pressing: {button}")
            press_button(pyboy, button)
            # Short pause between buttons so the game can process each input
            for _ in range(30):
                pyboy.tick()

        # Settle frames after the full sequence
        for _ in range(30):
            pyboy.tick()

        time.sleep(0.1)

except KeyboardInterrupt:
    print("Stopped.")
finally:
    pyboy.stop()
