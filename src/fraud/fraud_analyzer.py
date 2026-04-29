import ollama


class FraudAnalyzer:

    def __init__(self):
        pass

    # ---------------------------
    # 🔹 Slabbing
    # ---------------------------
    def amount_slab(self, amount):
        if amount < 5000:
            return "low"
        elif amount < 50000:
            return "medium"
        else:
            return "high"

    def time_slab(self, time_str):
        time_part, suffix = time_str.split()
        hour, minute = map(int, time_part.split(":"))

        if suffix == "PM" and hour != 12:
            hour += 12
        if suffix == "AM" and hour == 12:
            hour = 0

        if 0 <= hour < 5:
            return "late_night"
        elif 5 <= hour < 8:
            return "early_morning"
        elif 8 <= hour < 20:
            return "day"
        else:
            return "evening"

    def account_age_slab(self, days):
        if days < 7:
            return "new (<7 days)"
        elif days < 90:
            return "mid (7-90 days)"
        else:
            return "old (>90 days)"

    # ---------------------------
    # 🔹 Features
    # ---------------------------
    def extract_features(self, transaction):
        features = {}

        features["amount_slab"] = self.amount_slab(transaction["amount"])
        features["time_slab"] = self.time_slab(transaction["time"])
        features["account_age_slab"] = self.account_age_slab(
            transaction.get("account_age_days", 30)
        )

        features["high_amount"] = 1 if features["amount_slab"] == "high" else 0
        features["new_device"] = 1 if transaction["device"] == "new" else 0
        features["odd_time"] = 1 if features["time_slab"] == "late_night" else 0

        features["high_velocity"] = (
            1 if transaction.get("transactions_last_1hr", 0) > 3 else 0
        )

        features["new_location"] = (
            1 if transaction.get("location", "known") == "new" else 0
        )

        features["new_account"] = (
            1 if "new" in features["account_age_slab"] else 0
        )

        return features

    # ---------------------------
    # 🔹 Scoring
    # ---------------------------
    def compute_score(self, features):
        score = (
            0.3 * features["high_amount"] +
            0.2 * features["new_device"] +
            0.15 * features["odd_time"] +
            0.15 * features["high_velocity"] +
            0.1 * features["new_location"] +
            0.1 * features["new_account"]
        )
        return round(score, 2)

    def risk_label(self, score):
        if score >= 0.7:
            return "High Risk"
        elif score >= 0.4:
            return "Medium Risk"
        else:
            return "Low Risk"

    # ---------------------------
    # 🔹 Explanation
    # ---------------------------
    def generate_explanation(self, transaction, features, score, risk):

        safe_transaction = {
            "amount": transaction["amount"],
            "device": transaction["device"],
            "time": transaction["time"],
            "transactions_last_1hr": transaction.get("transactions_last_1hr", 0),
            "location": transaction.get("location", "known"),
            "account_age": features["account_age_slab"]
        }

        prompt = f"""
    You are a fraud detection expert.

    STRICT RULES:
    - Output must match the given Risk Level: {risk}
    - Do NOT contradict the risk score
    - Do NOT mention feature names like 'odd_time', 'high_velocity'
    - Do NOT list internal flags
    - Keep explanation concise and professional

    Transaction:
    {safe_transaction}

    Risk Level: {risk}
    Risk Score: {score}

    Explain:
    - Why this transaction is risky or safe
    - Mention patterns like late-night activity, unusual behavior, etc.
    """

        response = ollama.chat(
            model="llama3:instruct",
            messages=[{"role": "user", "content": prompt}]
        )

        return response["message"]["content"]

    def classify_fraud_type(self, features):
        """
        Simple rule-based classification
        """

        if features["new_account"] and features["new_device"] and features["new_location"]:
            return "Account Takeover (ATO)"

        elif features["high_velocity"] and features["new_location"]:
            return "Mule Activity"

        elif features["high_amount"] and features["new_device"]:
            return "Card Fraud"

        else:
            return "Suspicious Transaction"
            
    # ---------------------------
    # 🔹 Main
    # ---------------------------
    def analyze(self, transaction):
        features = self.extract_features(transaction)
        score = self.compute_score(features)
        risk = self.risk_label(score)

        explanation = self.generate_explanation(
            transaction, features, score, risk
        )

        fraud_type = self.classify_fraud_type(features)

        return {
            "risk": risk,
            "score": score,
            "fraud_type": fraud_type,
            "explanation": explanation
        }