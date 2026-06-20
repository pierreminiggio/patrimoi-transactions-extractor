import json
import os
import sys
from google import genai

# --- Configuration via environment / args ---
API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    print("ERROR: GEMINI_API_KEY environment variable is not set.")
    raise SystemExit(1)

if len(sys.argv) < 3:
    print("Usage: python extract_transactions.py <input_pdf_path> <output_json_path>")
    raise SystemExit(1)

PDF_PATH = sys.argv[1]
OUTPUT_PATH = sys.argv[2]

client = genai.Client(api_key=API_KEY)

# Upload the PDF
with open(PDF_PATH, "rb") as f:
    pdf_bytes = f.read()

prompt = """
Extract every money transaction from this bank statement PDF.

First, locate the statement period stated at the top of the document (it will appear as a date range, such as a "from X to Y" style heading, often near the title). Use the start and end dates of this period to determine the correct year for every transaction date, since individual transaction dates in the table typically only show day and month, not the year.

Rule for inferring the year:
- If the statement period falls entirely within a single calendar year, use that year for all transactions.
- If the statement period spans two different calendar years (i.e. it starts in one year and ends in the next), compare each transaction's month to the period's start and end months: transactions whose month is closer to the period's start belong to the start year, and transactions whose month is closer to the period's end belong to the end year. For example, if a period starts in a late month of one year and ends in an early month of the following year, transactions in that late-year month take the start year, and transactions in that early-year month take the end year.

Also locate the statement's overall starting balance (the account balance at the very beginning of the period, before any listed transactions). You will use this as the starting point to calculate a running balance for each individual transaction.

Return ONLY plain text in pipe-delimited format, no markdown, no code fences, no explanation.

First line must be this exact header:
operation_date|description|debit|credit|starting_balance|ending_balance

Then one line per transaction, using these rules:
- operation_date: the date from the left-most "Date" column (do not use any "Valeur"/value-date column, even if present), formatted as YYYY-MM-DD using the inferred year
- description: full operation text, with any pipe characters removed if present, and internal line breaks replaced with a single space
- debit: the debit amount as a plain number with a period decimal separator (e.g. 3.99), or empty if not a debit
- credit: the credit amount as a plain number with a period decimal separator, or empty if not a credit
- starting_balance: the account balance immediately BEFORE this transaction is applied (equal to the previous transaction's ending_balance, or the statement's overall starting balance for the very first transaction)
- ending_balance: the account balance immediately AFTER this transaction is applied (starting_balance minus debit, or plus credit)

Process transactions in the exact order they appear in the document, and calculate each balance sequentially so that one transaction's ending_balance becomes the next transaction's starting_balance.

Do not skip any transaction, including small commission or fee lines.

The final transaction's ending_balance must match the statement's overall ending balance shown in the document. If it does not, recheck your debit/credit values and ordering.
"""

try:
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "application/pdf",
                            "data": pdf_bytes
                        }
                    },
                    {"text": prompt}
                ]
            }
        ]
    )
except Exception as e:
    error_text = str(e)
    if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
        print("Rate limit reached. Daily quotas typically reset at midnight Pacific Time. "
              "Wait a bit and try again, or check your usage at https://aistudio.google.com")
    else:
        print(f"API call failed: {error_text}")
    raise SystemExit(1)

lines = response.text.strip().split("\n")
header = lines[0].split("|")

transactions = []
for line in lines[1:]:
    if line.strip():
        fields = line.split("|")
        transactions.append(dict(zip(header, fields)))

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(transactions, f, ensure_ascii=False, indent=2)

print(f"Saved {len(transactions)} transactions to {OUTPUT_PATH}")
