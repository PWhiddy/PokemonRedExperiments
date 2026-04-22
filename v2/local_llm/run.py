import ollama
import base64
import time
import json
import re
from io import BytesIO
from pyboy import PyBoy
from pyboy.utils import WindowEvent

NOTES_FILE = "notes.txt"

overall_think = False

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


# ---------------------------------------------------------------------------
# Memory addresses
# ---------------------------------------------------------------------------
PLAYER_X_ADDR          = 0xD362
PLAYER_Y_ADDR          = 0xD361
MAP_ID_ADDR            = 0xD35E
TILESET_ID_ADDR        = 0xD367
 
COLLISION_PTR_ADDR     = 0xD530   # W_TILESETCOLLISIONPTR (2-byte LE → ROM)
TALKING_OVER_ADDR      = 0xD532   # W_TILESETTALKINGOVERTILES (3 bytes)
 
NUM_WARPS_ADDR         = 0xD3AE   # wNumberOfWarps
WARP_ENTRIES_ADDR      = 0xD3AF   # wWarpEntries: Y, X, warp_id, dest_map (4 bytes each)
MAX_WARPS              = 32
 
NUM_SIGNS_ADDR         = 0xD4B0   # wNumSigns
SIGN_COORDS_ADDR       = 0xD4B1   # wSignCoords: Y, X pairs (2 bytes each, up to 16)
 
TILE_BUF_ADDR          = 0xC3A0   # 20×18 screen tile buffer
SCREEN_COLS            = 20
SCREEN_ROWS            = 18
 
SPRITE_TABLE_BASE      = 0xC100
SPRITE_SLOT_SIZE       = 0x10
SPRITE_SLOTS           = 16
OFS_IMAGE_IDX          = 0x02     # 0xFF = inactive
OFS_Y_PIX              = 0x04
OFS_X_PIX              = 0x06
SPRITE_TILE_PX         = 8
 
PLAYER_SCREEN_COL      = 9
PLAYER_SCREEN_ROW      = 8
 
# Tileset name lookup
TILESET_NAMES = {
    0:"OVERWORLD",    1:"REDS_HOUSE_1",  2:"MART",         3:"FOREST",
    4:"REDS_HOUSE_2", 5:"DOJO",          6:"POKECENTER",   7:"GYM",
    8:"HOUSE",        9:"FOREST_GATE",   10:"MUSEUM",      11:"UNDERGROUND",
    12:"GATE",        13:"SHIP",         14:"SHIP_PORT",   15:"CEMETERY",
    16:"INTERIOR",    17:"CAVERN",       18:"LOBBY",       19:"MANSION",
    20:"LAB",         21:"CLUB",         22:"FACILITY",    23:"PLATEAU",
}
 
MAP_NAMES = {
    0x00:"Pallet Town",       0x01:"Viridian City",     0x02:"Pewter City",
    0x03:"Cerulean City",     0x04:"Lavender Town",     0x05:"Vermilion City",
    0x06:"Celadon City",      0x07:"Fuchsia City",      0x08:"Cinnabar Island",
    0x09:"Indigo Plateau",    0x0A:"Saffron City",
    0x0C:"Route 1",           0x0D:"Route 2",           0x0E:"Route 3",
    0x0F:"Route 4",           0x10:"Route 5",           0x11:"Route 6",
    0x12:"Route 7",           0x13:"Route 8",           0x14:"Route 9",
    0x15:"Route 10",          0x16:"Route 11",          0x17:"Route 12",
    0x18:"Route 13",          0x19:"Route 14",          0x1A:"Route 15",
    0x1B:"Route 16",          0x1C:"Route 17",          0x1D:"Route 18",
    0x25:"Player's House 1F", 0x26:"Player's House 2F",
    0x27:"Rival's House",     0x28:"Oak's Lab",
    0x33:"Pokémon Center",    0x34:"Poké Mart",
    0x52:"Mt. Moon B1F",      0x53:"Mt. Moon B2F",      0x59:"Viridian Forest",
}
 
 
# ---------------------------------------------------------------------------
# Read walkable tile set from ROM via the game's own collision pointer
# ---------------------------------------------------------------------------
 
def read_walkable_set(pyboy: PyBoy) -> frozenset:
    """
    W_TILESETCOLLISIONPTR (0xD530) → 2-byte LE ROM address of an
    0xFF-terminated list of walkable tile IDs for the current tileset.
    """
    mem = pyboy.memory
    lo  = mem[COLLISION_PTR_ADDR]
    hi  = mem[COLLISION_PTR_ADDR + 1]
    ptr = lo | (hi << 8)
 
    walkable = set()
    for offset in range(256):          # safety cap
        tile_id = mem[ptr + offset]
        if tile_id == 0xFF:
            break
        walkable.add(tile_id)
    return frozenset(walkable)
 
 
# ---------------------------------------------------------------------------
# Read counter / talking-over tile IDs from the loaded tileset header
# ---------------------------------------------------------------------------
 
def read_counter_tiles(pyboy: PyBoy) -> frozenset:
    """
    W_TILESETTALKINGOVERTILES (0xD532) holds 3 tile IDs.
    0xFF entries are unused slots – ignore them.
    These are tiles the player can "talk over" (shop counters, reception desks).
    """
    mem = pyboy.memory
    ids = {mem[TALKING_OVER_ADDR + i] for i in range(3)}
    ids.discard(0xFF)
    return frozenset(ids)
 
 
# ---------------------------------------------------------------------------
# Read warp entries and convert to screen tile coordinates
# ---------------------------------------------------------------------------
 
def read_warp_screen_coords(pyboy: PyBoy) -> set:
    """
    Return a set of (screen_col, screen_row) positions that are warp/door tiles
    on the current screen.
 
    Each warp entry is 4 bytes: map_Y, map_X, warp_id, dest_map_id.
    The player is always at screen position (PLAYER_SCREEN_COL, PLAYER_SCREEN_ROW),
    so the map tile at screen (0,0) is (player_x - 9, player_y - 8).
    """
    mem        = pyboy.memory
    num_warps  = mem[NUM_WARPS_ADDR]
    if num_warps > MAX_WARPS:
        num_warps = MAX_WARPS
 
    # Map tile coordinates of the top-left corner of the screen
    player_x = mem[PLAYER_X_ADDR]
    player_y = mem[PLAYER_Y_ADDR]
    map_left = player_x - PLAYER_SCREEN_COL
    map_top  = player_y - PLAYER_SCREEN_ROW
 
    warp_coords = set()
    for i in range(num_warps):
        base  = WARP_ENTRIES_ADDR + i * 4
        map_y = mem[base]
        map_x = mem[base + 1]
        screen_col = map_x - map_left
        screen_row = map_y - map_top
        if 0 <= screen_col < SCREEN_COLS and 0 <= screen_row < SCREEN_ROWS:
            warp_coords.add((screen_col, screen_row))
    return warp_coords
 
 
def read_sign_screen_coords(pyboy: PyBoy) -> set:
    """Signs: wNumSigns (0xD4B0), wSignCoords (0xD4B1) Y,X pairs."""
    mem       = pyboy.memory
    num_signs = min(mem[NUM_SIGNS_ADDR], 16)
    player_x  = mem[PLAYER_X_ADDR]
    player_y  = mem[PLAYER_Y_ADDR]
    map_left  = player_x - PLAYER_SCREEN_COL
    map_top   = player_y - PLAYER_SCREEN_ROW
    coords = set()
    for i in range(num_signs):
        map_y = mem[SIGN_COORDS_ADDR + i * 2]
        map_x = mem[SIGN_COORDS_ADDR + i * 2 + 1]
        sc = map_x - map_left
        sr = map_y - map_top
        if 0 <= sc < SCREEN_COLS and 0 <= sr < SCREEN_ROWS:
            coords.add((sc, sr))
    return coords
 
 
# ---------------------------------------------------------------------------
 
def get_npc_tile_coords(pyboy: PyBoy) -> set:
    """
    Slot 0 = player (skipped). Slots 1–15 = NPCs/objects.
    C1x2 == 0xFF means inactive/off-screen.
    C1x4 = Y pixels (4px above tile centre), C1x6 = X pixels.
    """
    mem      = pyboy.memory
    occupied = set()
    for slot in range(1, SPRITE_SLOTS):
        base      = SPRITE_TABLE_BASE + slot * SPRITE_SLOT_SIZE
        image_idx = mem[base + OFS_IMAGE_IDX]
        if image_idx == 0xFF:
            continue
        y_px     = mem[base + OFS_Y_PIX]
        x_px     = mem[base + OFS_X_PIX]
        tile_col = x_px // SPRITE_TILE_PX
        tile_row = (y_px + 4) // SPRITE_TILE_PX
        if 0 <= tile_col < SCREEN_COLS and 0 <= tile_row < SCREEN_ROWS:
            occupied.add((tile_col, tile_row))
    return occupied
 
 
# ---------------------------------------------------------------------------
# Tile classification  –  pure function of the data above, no name guessing
# ---------------------------------------------------------------------------
 
# Category constants used in the grid
CAT_PLAYER   = "player"
CAT_NPC      = "npc"
CAT_WARP     = "warp"      # door / stairs / warp pad
CAT_COUNTER  = "counter"   # talk-over tile (shop desk, reception)
CAT_SIGN     = "sign"      # readable sign
CAT_WALKABLE = "floor"     # walkable, no special function
CAT_WALL     = "wall"      # impassable
 
# Display characters and walkability for each category
CAT_INFO = {
    #  category     char  walkable  description
    CAT_PLAYER:   ("@",   True,   "player"),
    CAT_NPC:      ("N",   False,  "NPC (blocks movement)"),
    CAT_WARP:     ("D",   True,   "warp / door / stairs"),
    CAT_COUNTER:  ("=",   False,  "counter (talk-over)"),
    CAT_SIGN:     ("?",   False,  "sign (readable)"),
    CAT_WALKABLE: (" ",   True,   "walkable floor"),
    CAT_WALL:     ("█",   False,  "impassable"),
}
 
 
def classify_tile(tile_id, screen_pos, is_npc, is_warp, is_sign,
                  walkable_ids, counter_ids, is_player):
    if is_player:
        return CAT_PLAYER
    if is_npc:
        return CAT_NPC
    if is_warp:
        return CAT_WARP
    if tile_id in counter_ids:
        return CAT_COUNTER
    if is_sign:
        return CAT_SIGN
    if tile_id in walkable_ids:
        return CAT_WALKABLE
    return CAT_WALL
 
 
# ---------------------------------------------------------------------------
# Main state reader
# ---------------------------------------------------------------------------
 
def read_game_state(pyboy: PyBoy) -> dict:
    mem          = pyboy.memory
    player_x     = mem[PLAYER_X_ADDR]
    player_y     = mem[PLAYER_Y_ADDR]
    map_id       = mem[MAP_ID_ADDR]
    tileset_id   = mem[TILESET_ID_ADDR]
 
    walkable_ids = read_walkable_set(pyboy)
    counter_ids  = read_counter_tiles(pyboy)
    warp_coords  = read_warp_screen_coords(pyboy)
    sign_coords  = read_sign_screen_coords(pyboy)
    npc_coords   = get_npc_tile_coords(pyboy)
    raw_tiles    = [mem[TILE_BUF_ADDR + i] for i in range(SCREEN_ROWS * SCREEN_COLS)]
 
    grid = []
    for row_idx in range(SCREEN_ROWS):
        row = []
        for col_idx in range(SCREEN_COLS):
            pos     = (col_idx, row_idx)
            tile_id = raw_tiles[row_idx * SCREEN_COLS + col_idx]
            cat     = classify_tile(
                tile_id      = tile_id,
                screen_pos   = pos,
                is_player    = (pos == (PLAYER_SCREEN_COL, PLAYER_SCREEN_ROW)),
                is_npc       = pos in npc_coords,
                is_warp      = pos in warp_coords,
                is_sign      = pos in sign_coords,
                walkable_ids = walkable_ids,
                counter_ids  = counter_ids,
            )
            row.append({"cat": cat, "tile_id": tile_id})
        grid.append(row)
 
    return {
        "player_x":    player_x,
        "player_y":    player_y,
        "map_id":      map_id,
        "tileset_id":  tileset_id,
        "walkable_ids": walkable_ids,
        "counter_ids":  counter_ids,
        "grid":        grid,
    }
 
 
# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
 
def format_state(state: dict) -> str:
    lines = []
    map_name = MAP_NAMES.get(state["map_id"], f"Map 0x{state['map_id']:02X}")
    ts_name  = TILESET_NAMES.get(state["tileset_id"], str(state["tileset_id"]))
 
    lines.append("=" * 50)
    lines.append(f"  MAP      : {map_name}  (ID=0x{state['map_id']:02X})")
    lines.append(f"  TILESET  : {ts_name}")
    lines.append(f"  POSITION : X={state['player_x']}, Y={state['player_y']}")
    lines.append("=" * 50)
    lines.append("")
 
    # ── grid (2 chars per cell: symbol + walkability flag) ──────────────────
    col_hdr = "    " + "".join(f"{c % 10} " for c in range(SCREEN_COLS))
    lines.append(col_hdr)
    lines.append("    " + "- " * SCREEN_COLS)
 
    for r, row in enumerate(state["grid"]):
        cells = ""
        for cell in row:
            ch, walkable, _ = CAT_INFO[cell["cat"]]
            cells += ch + (" " if walkable else "!")
        lines.append(f"{r:2}| {cells}")
 
    lines.append("")
    lines.append("  Symbol  Walkable  Meaning")
    lines.append("  ------  --------  -------")
    for cat, (ch, walkable, desc) in CAT_INFO.items():
        w = "yes" if walkable else "no "
        lines.append(f"    {ch}       {w}     {desc}")
 
    return "\n".join(lines)
 
 
def summarise(pyboy: PyBoy) -> str:
    return format_state(read_game_state(pyboy))
 


# --- Notes tool ---

def read_notes():
    try:
        with open(NOTES_FILE, "r") as f:
            lines = f.read().splitlines()
        return lines
    except FileNotFoundError:
        return []

def write_notes(lines):
    with open(NOTES_FILE, "w") as f:
        f.write("\n".join(lines))

def apply_note_edit(op):
    """
    Apply a single note operation. op is a dict like:
      {"action": "add",    "text": "Need to get Pokédex"}
      {"action": "remove", "line": 2}
      {"action": "edit",   "line": 2, "text": "Got Pokédex"}
    Line numbers are 1-indexed.
    """
    lines = read_notes()
    action = op.get("action")
    if action == "add":
        lines.append(op["text"])
    elif action == "remove":
        idx = op["line"] - 1
        if 0 <= idx < len(lines):
            lines.pop(idx)
    elif action == "edit":
        idx = op["line"] - 1
        if 0 <= idx < len(lines):
            lines[idx] = op["text"]
    write_notes(lines)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "edit_notes",
            "description": (
                "Add, remove, or edit a single line in notes.txt. "
                "Use this to track goals, progress, and observations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "remove", "edit"],
                        "description": "'add' appends a new line, 'remove' deletes line N, 'edit' replaces line N.",
                    },
                    "text": {
                        "type": "string",
                        "description": "The note text (required for 'add' and 'edit').",
                    },
                    "line": {
                        "type": "integer",
                        "description": "1-indexed line number (required for 'remove' and 'edit').",
                    },
                },
                "required": ["action"],
            },
        },
    }
]

# --- Game helpers ---

def frame_to_base64(pyboy):
    buf = BytesIO()
    pyboy.screen.image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def press_button(pyboy, button, hold_frames=10):
    press, release = BUTTONS[button]
    pyboy.send_input(press)
    for _ in range(hold_frames):
        pyboy.tick()
    pyboy.send_input(release)
    for _ in range(5):
        pyboy.tick()

# --- Model call ---

def ask_model_for_action(pyboy, conversation_history, model="qwen3.5:27b"):
    image_b64 = frame_to_base64(pyboy)
    notes = read_notes()
    notes_block = "\n".join(f"{i+1}. {l}" for i, l in enumerate(notes)) if notes else "(empty)"
    tile_view = summarise(pyboy)
    print(tile_view)
    system_prompt = f"""You are an AI playing a GameBoy game.
You have a persistent notes file to track goals and progress:

--- NOTES ---
{notes_block}
-------------

--- Screen view tile view ---
{tile_view}
--------

At each turn you MUST do two things:
1. Optionally call edit_notes once to add, remove, or edit a line (update goals/progress). Most steps you should not need to modify notes. Notes are for tracking short term and long term goals. Make sure to remove old messages which are no longer needed.
2. Reply with a JSON action — no markdown:
   {{"intention": "walk north and interact", "buttons": ["up", "up", "a"] }}

Valid buttons: up, down, left, right, a, b, start, select (1–8 per turn)."""

    messages = [{"role": "system", "content": system_prompt}]
    messages += conversation_history
    messages.append({
        "role": "user",
        "content": "What buttons should be pressed next?",
    #    "images": [image_b64],
    })

    # First call — model may call the tool
    response = ollama.chat(
        model=model,
        options={"num_ctx": 32768},
        messages=messages,
        tools=TOOLS,
        think=overall_think,
    )

    msg = response.message

    # Handle tool call if present
    if msg.tool_calls:
        for tc in msg.tool_calls:
            if tc.function.name == "edit_notes":
                op = tc.function.arguments
                apply_note_edit(op)
                updated = read_notes()
                print(f"\033[36m[notes] {op} → notes now: {updated}\033[0m")

        # Second call to get the button JSON after the tool use
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": msg.tool_calls})
        messages.append({
            "role": "tool",
            "content": json.dumps({"notes": read_notes()}),
        })

        stream = ollama.chat(
            model=model,
            options={"num_ctx": 32768},
            messages=messages,
            think=overall_think,
            stream=True,
        )
        reply = ""
        for chunk in stream:
            if chunk.message.content:
                print(chunk.message.content, end="", flush=True)
                reply += chunk.message.content
        print()
        return reply

    # No tool call — stream the response directly
    # (Re-issue as streaming for consistent output)
    stream = ollama.chat(
        model=model,
        options={"num_ctx": 32768},
        messages=messages,
        tools=TOOLS,
        think=overall_think,
        stream=True,
    )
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
                print()
            print(chunk.message.content, end="", flush=True)
            reply += chunk.message.content
    print()
    return reply

# --- JSON parser ---

def parse_buttons(response_text):
    try:
        clean = re.sub(r"```.*?```", "", response_text, flags=re.DOTALL).strip()
        data = json.loads(clean)
        buttons = [b for b in data.get("buttons", []) if b in BUTTONS][:8]
        intention = data.get("intention", "")
        return (buttons or ["a"]), intention or "no intention given"
    except Exception:
        found = [btn for btn in BUTTONS if btn in response_text.lower()]
        return (found[:8] if found else ["a"]), "fallback"

# --- Main loop ---

pyboy = PyBoy("../../PokemonRed.gb", window="SDL2")
with open("../updated_pyboy_init.state", "rb") as f:
    pyboy.load_state(f)

for _ in range(10):
    pyboy.tick()

conversation_history = []
MAX_HISTORY = 3 #10

#print(summarise(pyboy))

try:
    while True:
        response_text = ask_model_for_action(pyboy, conversation_history)
        buttons, intention = parse_buttons(response_text)
        print(f"Model → {buttons}  intention: {intention}")

        conversation_history.append({"role": "user", "content": "What buttons should be pressed next?"})
        conversation_history.append({"role": "assistant", "content": response_text})
        if len(conversation_history) > MAX_HISTORY * 2:
            conversation_history = conversation_history[-(MAX_HISTORY * 2):]

        for i, button in enumerate(buttons):
            print(f"  [{i+1}/{len(buttons)}] pressing: {button}")
            press_button(pyboy, button)
            for _ in range(30):
                pyboy.tick()

        for _ in range(30):
            pyboy.tick()

        time.sleep(0.1)

except KeyboardInterrupt:
    print("Stopped.")
finally:
    pyboy.stop()
