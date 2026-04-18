"""
Offline news + NLP module.
Returns realistic-looking headlines and keyword-based sentiment.
Replace fetch_news() with a real NewsAPI call when deploying online.
"""
import random
from typing import List, Dict

HEADLINES = [
    ("Delhi records worst AQI in 5 years as crop burning season peaks", "Times of India"),
    ("Beijing issues red alert as PM2.5 surges past hazardous threshold", "China Daily"),
    ("New air quality sensors installed across London to track pollution", "BBC News"),
    ("Scientists link long-term smog exposure to rising asthma cases", "Reuters"),
    ("Paris bans diesel vehicles on alternate days amid poor air quality", "Le Monde"),
    ("Sydney reports record clean air days following strict emission rules", "The Guardian"),
    ("WHO warns 99% of world population breathes unhealthy air daily", "WHO Press"),
    ("Electric vehicle adoption in Seoul dramatically cuts roadside NO2", "Korea Herald"),
    ("Jakarta smog emergency: schools and offices ordered to close", "Jakarta Post"),
    ("Mumbai's Marine Drive ranked among most polluted coastal zones", "Hindustan Times"),
    ("New York hits cleanest air since 1970 after Green City initiative", "NY Times"),
    ("Mexico City launches real-time AQI app for 22 million residents", "El Universal"),
    ("Toronto air quality improves as coal plants phase out by 2025", "CBC News"),
    ("Cairo dust storms push AQI into hazardous category for third week", "Al-Ahram"),
    ("Singapore's NEA tightens industrial emission standards nationwide", "Straits Times"),
]

POS = {"clean","record","improves","improves","initiative","clean","installs","reduces","initiative","best","low"}
NEG = {"worst","hazardous","smog","pollution","alert","surge","ban","close","emergency","toxic","unhealthy","danger"}


def fetch_news(city: str = "") -> List[Dict]:
    random.shuffle(HEADLINES)
    return [{"title": h, "source": s, "url": "#"} for h, s in HEADLINES]


def analyze_sentiment(articles: List[Dict]) -> Dict[str, int]:
    counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
    for a in articles:
        words = set(a["title"].lower().split())
        if words & NEG:
            counts["Negative"] += 1
        elif words & POS:
            counts["Positive"] += 1
        else:
            counts["Neutral"] += 1
    return counts
