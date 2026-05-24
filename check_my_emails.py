import os
import re
import torch
import base64
from transformers import BertTokenizer, BertForSequenceClassification
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

# ── CONFIG ──────────────────────────────────────────────────────────────────
MODEL_PATH = r"C:\Users\KRISH MALHOTRA\PhishBert\final_model"
MAX_LEN    = 128
NUM_EMAILS = 20
SCOPES     = ["https://www.googleapis.com/auth/gmail.readonly"]
# ────────────────────────────────────────────────────────────────────────────

def get_gmail_service():
    creds = None

    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            # ── Manual URL flow (no browser popup needed) ──
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            flow.redirect_uri = "urn:ietf:wg:oauth:2.0:oob"

            auth_url, _ = flow.authorization_url(prompt="consent")
            print("\n" + "="*60)
            print("STEP 1: Open this URL in your browser:")
            print(auth_url)
            print("="*60)
            print("STEP 2: Sign in with your Google account")
            print("STEP 3: Copy the code shown and paste it below")
            print("="*60 + "\n")

            code = input("Paste the authorization code here: ").strip()
            flow.fetch_token(code=code)
            creds = flow.credentials

        with open("token.json", "w") as f:
            f.write(creds.to_json())
        print(" token.json saved!\n")

    return build("gmail", "v1", credentials=creds)


def extract_email_text(service, msg_id):
    msg = service.users().messages().get(userId="me", id=msg_id, format="full").execute()
    headers = {h["name"]: h["value"] for h in msg["payload"].get("headers", [])}
    subject = headers.get("Subject", "")
    sender  = headers.get("From", "")

    body = ""
    def get_body(parts):
        text = ""
        for part in parts:
            if part.get("mimeType") == "text/plain" and "data" in part.get("body", {}):
                text += base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="ignore")
            if "parts" in part:
                text += get_body(part["parts"])
        return text

    payload = msg["payload"]
    if "parts" in payload:
        body = get_body(payload["parts"])
    elif "body" in payload and "data" in payload["body"]:
        body = base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="ignore")

    return subject, sender, body


def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict(texts, model, tokenizer, device):
    encodings = tokenizer(texts, truncation=True, padding="max_length",
                          max_length=MAX_LEN, return_tensors="pt")
    encodings = {k: v.to(device) for k, v in encodings.items()}
    with torch.no_grad():
        outputs = model(**encodings)
    probs       = torch.softmax(outputs.logits, dim=1)
    preds       = torch.argmax(probs, dim=1).cpu().tolist()
    confidences = probs.cpu().tolist()
    return preds, confidences


def main():
    print("Loading PhishBert model...")
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model     = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()
    print(f"Model loaded on {device}\n")

    print("Connecting to Gmail...")
    service  = get_gmail_service()
    results  = service.users().messages().list(userId="me", maxResults=NUM_EMAILS).execute()
    messages = results.get("messages", [])
    print(f"Fetched {len(messages)} emails\n")
    print("=" * 70)

    phishing_count = 0
    for i, msg_meta in enumerate(messages):
        subject, sender, body = extract_email_text(service, msg_meta["id"])
        combined = preprocess(f"{subject} {sender} {body}")

        preds, confidences = predict([combined], model, tokenizer, device)
        label      = " PHISHING" if preds[0] == 1 else " Legitimate"
        confidence = confidences[0][preds[0]] * 100

        if preds[0] == 1:
            phishing_count += 1

        print(f"[{i+1:02d}] {label}  ({confidence:.1f}% confidence)")
        print(f"     From   : {sender[:60]}")
        print(f"     Subject: {subject[:60]}")
        print()

    print("=" * 70)
    print(f"Summary: {phishing_count} phishing / {len(messages) - phishing_count} legitimate out of {len(messages)} emails")


if __name__ == "__main__":
    main()