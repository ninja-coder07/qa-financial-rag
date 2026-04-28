import ollama

class FraudAnalyzer:

    def __init__(self):
        pass

    def rule_based_score(self, transaction):
        score = 0

        if transaction["amount"] > 50000:
            score += 2

        if transaction["device"] == "new":
            score += 2

        if "AM" in transaction["time"]:
            score += 1

        return score

    def risk_label(self, score):
        if score >= 4:
            return "High Risk"
        elif score >= 2:
            return "Medium Risk"
        else:
            return "Low Risk"

    def analyze(self, transaction):
        score = self.rule_based_score(transaction)
        risk = self.risk_label(score)

        prompt = f"""
You are a fraud detection expert.

Transaction:
{transaction}

Risk Score: {score}
Risk Level: {risk}

Explain why this transaction is risky or safe.
"""

        response = ollama.chat(
            model="llama3",
            messages=[{"role": "user", "content": prompt}]
        )

        explanation = response['message']['content']

        return {
            "risk": risk,
            "score": score,
            "explanation": explanation
        }