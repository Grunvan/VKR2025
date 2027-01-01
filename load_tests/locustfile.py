import random

from locust import HttpUser, between, task

SAMPLE_TEXTS = [
    "thank you for your help with the presentation today",
    "you are a stupid bitch and nobody likes you",
    "happy birthday wishing you a great year ahead",
    "shut the fuck up you pathetic idiot",
    "looking forward to the weekend trip with friends",
    "fuck off you worthless trash loser",
]


class ModerationApiUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task(1)
    def check_health(self):
        with self.client.get("/health", catch_response=True) as resp:
            if resp.status_code != 200 or resp.json().get("status") != "ok":
                resp.failure(f"unexpected health response: {resp.status_code}")

    @task(5)
    def predict_single(self):
        text = random.choice(SAMPLE_TEXTS)
        with self.client.post("/predict", params={"text": text}, catch_response=True) as resp:
            if resp.status_code != 200 or resp.json() not in ("hate and abusive", "no hate"):
                resp.failure(f"unexpected predict response: {resp.status_code} {resp.text}")

    @task(2)
    def predict_batch(self):
        batch = random.sample(SAMPLE_TEXTS, k=3)
        with self.client.post("/predict/batch", json={"texts": batch}, catch_response=True) as resp:
            if resp.status_code != 200 or len(resp.json().get("predictions", [])) != 3:
                resp.failure(f"unexpected batch response: {resp.status_code} {resp.text}")
