import os
import json
import time
import random
from openai import AzureOpenAI, RateLimitError
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', '.env'))

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
GPT_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o-mini")
DATA_FILE = "/Users/karthik/Documents/hosting/thirukkural/thirukkural-formatted.json"
CHECKPOINT_FILE = "/Users/karthik/Documents/hosting/thirukkural/thirukkural-simplified.json"
BATCH_SIZE = 10  # Process 10 couplets per API call

client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    max_retries=0
)

def simplify_batch(items):
    """Send a batch of couplets in one API call. Returns list of simplified strings."""
    numbered = "\n".join(
        f"{i+1}. {item['Couplet']}" for i, item in enumerate(items)
    )
    prompt = (
        "Rewrite each of the following Thirukkural couplets into very simple, easy-to-understand modern English. "
        "Return ONLY a numbered list matching the input numbers. "
        "Each simplified line must be plain text — no HTML, no quotes, no extra explanation.\n\n"
        f"{numbered}\n\nSimplified:"
    )

    max_retries = 10
    base_delay = 15
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=GPT_DEPLOYMENT,
                messages=[
                    {"role": "system", "content": "You simplify complex English into plain modern English. Output only a numbered list."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_tokens=BATCH_SIZE * 80  # ~80 tokens per simplified couplet
            )
            text = response.choices[0].message.content.strip()
            lines = []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                # Strip leading "1. ", "2. " etc.
                if line[0].isdigit() and ". " in line:
                    line = line.split(". ", 1)[1].strip()
                # Strip any accidental HTML tags
                line = line.replace("<br />", " ").replace("<br>", " ").strip('"').strip()
                lines.append(line)
            return lines
        except RateLimitError:
            delay = base_delay * (2 ** attempt) + random.uniform(0, 5)
            print(f"\nRate limited (batch starting ID {items[0]['ID']}). Retrying in {delay:.2f}s...")
            time.sleep(delay)
        except Exception as e:
            print(f"\nError on batch starting ID {items[0]['ID']}: {e}")
            time.sleep(5)

    # Fall back: return originals unchanged if all retries fail
    return [item["Couplet"] for item in items]


def main():
    print(f"Using deployment: {GPT_DEPLOYMENT}")

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        original_data = json.load(f)

    # Load checkpoint if exists
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            completed_data = json.load(f)
        completed_ids = {item["ID"] for item in completed_data}
        print(f"Resuming: {len(completed_ids)} already done.")
    else:
        completed_data = []
        completed_ids = set()

    remaining = [item for item in original_data if item["ID"] not in completed_ids]

    if not remaining:
        print("All 1330 records already simplified!")
        return

    print(f"Processing {len(remaining)} remaining records in batches of {BATCH_SIZE}...")

    try:
        for batch_start in range(0, len(remaining), BATCH_SIZE):
            batch = remaining[batch_start: batch_start + BATCH_SIZE]

            simplified_texts = simplify_batch(batch)

            for i, item in enumerate(batch):
                result = dict(item)  # copy
                if i < len(simplified_texts):
                    result["Couplet"] = simplified_texts[i]
                completed_data.append(result)

            # Save checkpoint after every batch
            completed_data_sorted = sorted(completed_data, key=lambda x: x["ID"])
            with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
                json.dump(completed_data_sorted, f, ensure_ascii=False, indent=4)

            done = len(completed_data)
            print(f"Progress: {done}/1330 ({done*100//1330}%)", end="\r")

            # Small delay between batches to stay under rate limit
            time.sleep(2)

    except KeyboardInterrupt:
        print("\nStopped. Progress saved to checkpoint.")

    total_done = len(completed_data)
    if total_done >= 1330:
        completed_data_sorted = sorted(completed_data, key=lambda x: x["ID"])
        with open(DATA_FILE, "w", encoding="utf-8") as f:
            json.dump(completed_data_sorted, f, ensure_ascii=False, indent=4)
        print(f"\nDone! All 1330 Kural couplets simplified and written to {DATA_FILE}")
    else:
        print(f"\nIncomplete: {total_done}/1330 done. Re-run to continue.")


if __name__ == "__main__":
    main()
