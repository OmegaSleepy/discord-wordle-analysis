import cv2
import numpy as np
import json
import os
import uuid

# --- Color mapping ---
target_colors = {
    "G": (83, 141, 78),
    "Y": (181, 159, 59),
    "W": (58, 58, 60),
    "E": (18, 18, 19)
}

PLAYERS_FOLDER = "players"
os.makedirs(PLAYERS_FOLDER, exist_ok=True)

def closest_color(rgb):
    r, g, b = map(int, rgb)  # <-- cast to int
    best_key = None
    best_dist = float("inf")
    for key, (tr, tg, tb) in target_colors.items():
        dist = abs(r - int(tr)) + abs(g - int(tg)) + abs(b - int(tb))
        if dist < best_dist:
            best_dist = dist
            best_key = key
    return best_key

def rgb_to_hex(rgb):
    return "#{:02X}{:02X}{:02X}".format(*rgb)

COLOR_TOLERANCE = 10  # max distance to consider colors "close enough"

def hex_to_rgb(hex_str):
    """Convert hex color string #RRGGBB to RGB tuple."""
    hex_str = hex_str.lstrip('#')
    return tuple(int(hex_str[i:i+2], 16) for i in (0, 2, 4))

def color_distance(c1, c2):
    """Calculate Euclidean distance between two RGB colors."""
    return ((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2 + (c1[2]-c2[2])**2) ** 0.5

def track_player(img_rgb, config, player_idx, img_debug):
    """
    Track a player's profile picture using average color.
    Draw a yellow dot in center and 4 blue dots around with radius.
    Match existing players using tolerance.
    """
    # Correct PFP coordinates
    cx = config['start_top_left_x'] + player_idx * config['player_x_offset'] + config['player_pfp_x']
    cy = config['start_top_left_y'] + config['player_pfp_y']
    radius = config['player_pfp_radius']

    # Extract square around pfp
    x1 = max(cx - radius, 0)
    y1 = max(cy - radius, 0)
    x2 = min(cx + radius, img_rgb.shape[1])
    y2 = min(cy + radius, img_rgb.shape[0])
    pfp_area = img_rgb[y1:y2, x1:x2]

    # Average color
    avg_color = tuple(np.mean(pfp_area.reshape(-1, 3), axis=0).astype(int))
    avg_hex = rgb_to_hex(avg_color)

    # Check existing players using tolerance
    username = None
    for file in os.listdir(PLAYERS_FOLDER):
        if file.endswith(".json"):
            path = os.path.join(PLAYERS_FOLDER, file)
            with open(path, "r") as f:
                data = json.load(f)
                existing_rgb = hex_to_rgb(data.get("color"))
                if color_distance(avg_color, existing_rgb) <= COLOR_TOLERANCE:
                    username = data.get("username")
                    break

    # New player if no match
    if username is None:
        username = f"player_{uuid.uuid4().hex[:6]}"
        player_file = os.path.join(PLAYERS_FOLDER, f"{uuid.uuid4().hex}.json")
        with open(player_file, "w") as f:
            json.dump({"color": avg_hex, "username": username}, f, indent=2)

    # --- Always draw debug dots ---
    cv2.circle(img_debug, (cx, cy), 3, (0, 255, 255), -1)  # Center yellow dot
    offsets = [(radius,0), (-radius,0), (0,radius), (0,-radius)]
    for dx, dy in offsets:
        cv2.circle(img_debug, (cx + dx, cy + dy), 2, (255,0,0), -1)

    return avg_hex, username


def analyze_wordle(image_file, num_players):
    # Load JSON config based on number of players
    config_file = f"config/config_{num_players}p.json"
    if not os.path.exists(config_file):
        print(f"Error: {config_file} does not exist!")
        return None

    with open(config_file, 'r') as f:
        config = json.load(f)

    config['image_file'] = image_file
    config['num_players'] = num_players

    # Load image
    img = cv2.imread(config['image_file'])
    if img is None:
        print(f"Error: Could not open {config['image_file']}")
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_debug = img.copy()

    rows, cols = 6, 5
    all_players_grids = []
    player_infos = []

    for player in range(config['num_players']):
        player_start_x = config['start_top_left_x'] + player * config['player_x_offset']
        grid_output = []

        # Track the player by pfp
        avg_hex, username = track_player(img_rgb, config, player, img_debug)
        player_infos.append({"hex": avg_hex, "username": username})

        for r in range(rows):
            row_data = []
            for c in range(cols):
                x = int(player_start_x + (c * (config['square_pixel_size'] + config['gap_between_squares'])))
                y = int(config['start_top_left_y'] + (r * (config['square_pixel_size'] + config['gap_between_squares'])))

                if y < img_rgb.shape[0] and x < img_rgb.shape[1]:
                    pixel_color = img_rgb[y, x]
                    status = closest_color(pixel_color)
                    row_data.append(status)

                    # Draw debug dot for grid
                    cv2.circle(img_debug, (x, y), radius=2, color=(0, 0, 255), thickness=-1)
                else:
                    row_data.append("?")
            grid_output.append(row_data)

        all_players_grids.append(grid_output)

    cv2.imwrite(config['debug_image_file'], img_debug)
    print(f"Debug image saved as {config['debug_image_file']}")

    return all_players_grids, player_infos

RESULTS_FILE = "wordle_results.json"

def save_wordle_results_optimized(day_number, players_grids, player_infos):
    # Load existing results safely
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    else:
        data = {}

    data.setdefault("players", {})
    data.setdefault("days", {})

    # Store player info separately
    for info in player_infos:
        username = info["username"]
        if username not in data["players"]:
            data["players"][username] = {"color": info.get("hex", "")}

    day_key = str(day_number)
    data["days"][day_key] = []

    for idx, grid in enumerate(players_grids):
        username = player_infos[idx]["username"]
        # Convert grid to strings
        grid_strings = ["".join(row) for row in grid]
        data["days"][day_key].append({
            "username": username,
            "grid": grid_strings
        })

    with open(RESULTS_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved optimized day {day_number} results to {RESULTS_FILE}")


DAYS_PLAYERS_FILE = "days_players.json"

# Load JSON
with open(DAYS_PLAYERS_FILE, "r") as f:
    days_data = json.load(f)

# Iterate properly
for day_entry in days_data["days"]:
    # Each entry is a dict with a single key/value
    day_str, num_players = list(day_entry.items())[0]
    day_number = int(day_str)
    image_file = f"wordle/day{day_number}.png"

    print(f"\nProcessing Day {day_number} ({num_players} players) from {image_file}...\n")
    players_grids, player_infos = analyze_wordle(image_file, num_players)

    save_wordle_results_optimized(day_number, players_grids, player_infos)