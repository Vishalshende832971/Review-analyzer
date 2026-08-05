"""
generate_sample_data.py — Creates two realistic synthetic review datasets
for demo/testing: product reviews and movie reviews.
"""

import csv
import random
import os
from datetime import datetime, timedelta

random.seed(42)

# ── Product Reviews ──────────────────────────────────────────────────────────

PRODUCT_CATEGORIES = ["Electronics", "Clothing", "Home & Kitchen", "Books", "Sports & Outdoors"]

PRODUCT_POSITIVE = [
    "Absolutely love this product! Exceeded my expectations in every way.",
    "Great quality for the price. Would definitely recommend to friends.",
    "Works perfectly and arrived quickly. Very happy with my purchase.",
    "Best purchase I've made this year. Outstanding quality and value.",
    "Excellent build quality and the product does exactly what it says.",
    "Very satisfied with this item. The material is premium and durable.",
    "Amazing product! It works flawlessly and looks great too.",
    "Fantastic value for money. The quality is surprisingly good.",
    "Love the design and functionality. Exactly what I needed.",
    "Superb quality! This has become my go-to product for daily use.",
    "Really impressed with how well this is made. Highly recommend it.",
    "Perfect fit and great quality. Will be ordering more soon.",
    "The product exceeded all my expectations. Simply outstanding.",
    "Great customer experience from start to finish. Product is top-notch.",
    "I'm thoroughly impressed. The craftsmanship is excellent.",
    "This product is a game changer. My workflow is so much better now.",
    "Incredible quality and the shipping was super fast. 5 stars!",
    "One of the best products I've purchased online. Very well made.",
    "Highly functional and aesthetically pleasing. Worth every penny.",
    "Comfortable, reliable, and well-designed. Couldn't ask for more.",
]

PRODUCT_NEGATIVE = [
    "Terrible quality. Broke after just two days of use.",
    "Very disappointed. The product looks nothing like the pictures.",
    "Waste of money. Doesn't work as advertised at all.",
    "Poor quality materials. Feels cheap and flimsy in hand.",
    "Arrived damaged and customer service was unhelpful.",
    "Not worth the price at all. Would not recommend to anyone.",
    "Product stopped working after a week. Very frustrating experience.",
    "The sizing is completely off and the material quality is awful.",
    "Extremely poor build quality. Falls apart with normal use.",
    "Returning this immediately. It's nothing like what was described.",
    "Horrible experience. The item was defective out of the box.",
    "Cheaply made and overpriced. Save your money and look elsewhere.",
    "Does not perform as advertised. Very misleading product listing.",
    "Took forever to arrive and then it didn't even work properly.",
    "Terrible durability. This won't last more than a few weeks.",
]

PRODUCT_NEUTRAL = [
    "It's okay. Nothing special but gets the job done.",
    "Average product. Not great, not terrible. Does what it says.",
    "Decent for the price point. There are better options available.",
    "It works but I expected a bit more for what I paid.",
    "Meets basic expectations but nothing to write home about.",
    "Standard quality. Not impressed but not disappointed either.",
    "Fair product. Has some good features but also some drawbacks.",
    "It's functional but the design could use some improvements.",
    "Middle of the road product. Adequate for occasional use.",
    "Received as expected. Neither thrilled nor disappointed.",
]

# ── Movie Reviews ────────────────────────────────────────────────────────────

MOVIE_GENRES = ["Action", "Comedy", "Drama", "Sci-Fi", "Horror"]

MOVIE_POSITIVE = [
    "An absolutely stunning film! The performances were extraordinary.",
    "One of the best movies I've seen this year. Brilliant storytelling.",
    "Masterfully directed with incredible cinematography throughout.",
    "The acting was phenomenal and the plot kept me on the edge of my seat.",
    "A must-watch! The visual effects are breathtaking and the story is compelling.",
    "Beautifully crafted film with depth and emotional resonance.",
    "Exceptional screenplay and flawless performances from the entire cast.",
    "This movie is a cinematic masterpiece. Every scene is perfectly composed.",
    "Absolutely loved it! Great pacing, amazing soundtrack, perfect ending.",
    "Riveting from start to finish. One of the best of the decade.",
    "The character development is superb and the dialogue is sharp.",
    "A triumph of filmmaking. This deserves all the awards recognition.",
    "Powerful performances and a story that stays with you long after.",
    "Visually spectacular with a deeply moving narrative at its core.",
    "The director's best work yet. An unforgettable cinematic experience.",
    "Gripping storyline with unexpected twists that kept me engaged.",
    "The ensemble cast delivers performances that are nothing short of amazing.",
    "A perfect blend of humor, heart, and spectacle. Highly recommended.",
    "This film raises the bar for the genre. Truly innovative filmmaking.",
    "Emotionally powerful and visually stunning. A rare achievement.",
]

MOVIE_NEGATIVE = [
    "Extremely boring and predictable plot. Total waste of time.",
    "Terrible acting combined with a confusing and incoherent storyline.",
    "I couldn't wait for this movie to end. One of the worst I've seen.",
    "The script was awful and the special effects looked incredibly cheap.",
    "Complete disappointment. The trailer was far better than the actual film.",
    "Painfully slow pacing and underdeveloped characters throughout.",
    "A mess of a movie. No clear direction or coherent narrative.",
    "Overhyped and underdelivered. Don't believe the marketing buzz.",
    "The dialogue was cringe-worthy and the plot holes were enormous.",
    "Forgettable movie with zero originality. Just a rehash of better films.",
    "Poorly edited and badly scored. Took me out of the story constantly.",
    "The longest two hours of my life. Nothing redeemable about this film.",
    "Disappointing sequel that ruins everything great about the original.",
    "Lazy writing and phoned-in performances. Hollywood at its worst.",
    "A complete waste of talented actors on a terrible script.",
]

MOVIE_NEUTRAL = [
    "It was an okay movie. Some good moments but nothing groundbreaking.",
    "Average entertainment. Good for a one-time watch on a lazy afternoon.",
    "Decent film with some interesting ideas but uneven execution.",
    "Not bad but not particularly memorable either. A middle-of-the-road film.",
    "Has its moments but ultimately doesn't leave a lasting impression.",
    "Solid performances but a predictable plot that lacks surprise.",
    "Entertaining enough but I wouldn't go out of my way to see it again.",
    "A competent film that plays it safe. Neither innovative nor offensive.",
    "Mixed bag. Some great scenes surrounded by mediocre filler.",
    "Watchable but forgettable. The genre has much better offerings.",
]


def random_date(start_year=2023, months=18):
    """Generate a random date within the past N months."""
    start = datetime(start_year, 1, 1)
    end = start + timedelta(days=months * 30)
    delta = end - start
    random_days = random.randint(0, delta.days)
    return (start + timedelta(days=random_days)).strftime("%Y-%m-%d")


def generate_product_reviews(n=500, filepath="data/sample_product_reviews.csv"):
    """Generate synthetic product review dataset."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    rows = []
    for _ in range(n):
        r = random.random()
        if r < 0.55:
            text = random.choice(PRODUCT_POSITIVE)
            rating = random.choice([4, 5])
            # Add slight variation
            variations = [
                " Shipping was fast too.",
                " Will buy again for sure.",
                "",
                " Great color options available.",
                " Perfect for gifting.",
            ]
            text += random.choice(variations)
        elif r < 0.80:
            text = random.choice(PRODUCT_NEGATIVE)
            rating = random.choice([1, 2])
            variations = [
                " Returning this immediately.",
                " Very disappointed with this purchase.",
                "",
                " Customer support was no help.",
                " Would give zero stars if possible.",
            ]
            text += random.choice(variations)
        else:
            text = random.choice(PRODUCT_NEUTRAL)
            rating = 3
            variations = [
                " Might try a different brand next time.",
                "",
                " It serves its purpose.",
                " Could be better for the price.",
            ]
            text += random.choice(variations)

        rows.append({
            "review_text": text,
            "date": random_date(),
            "product_category": random.choice(PRODUCT_CATEGORIES),
            "rating": rating,
        })

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["review_text", "date", "product_category", "rating"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Generated {len(rows)} product reviews -> {filepath}")


def generate_movie_reviews(n=500, filepath="data/sample_movie_reviews.csv"):
    """Generate synthetic movie review dataset."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    rows = []
    for _ in range(n):
        r = random.random()
        if r < 0.55:
            text = random.choice(MOVIE_POSITIVE)
            rating = random.choice([4, 5])
            variations = [
                " Will definitely watch again.",
                " Already recommending it to everyone.",
                "",
                " The soundtrack was incredible too.",
                " Perfect weekend movie.",
            ]
            text += random.choice(variations)
        elif r < 0.80:
            text = random.choice(MOVIE_NEGATIVE)
            rating = random.choice([1, 2])
            variations = [
                " Save your money.",
                " Wish I could get those two hours back.",
                "",
                " Stick with the original instead.",
                " Don't fall for the hype.",
            ]
            text += random.choice(variations)
        else:
            text = random.choice(MOVIE_NEUTRAL)
            rating = 3
            variations = [
                " Fine for background viewing.",
                "",
                " Had potential but fell short.",
                " Worth watching once on streaming.",
            ]
            text += random.choice(variations)

        rows.append({
            "review_text": text,
            "release_date": random_date(),
            "genre": random.choice(MOVIE_GENRES),
            "rating": rating,
        })

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["review_text", "release_date", "genre", "rating"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Generated {len(rows)} movie reviews -> {filepath}")


if __name__ == "__main__":
    generate_product_reviews()
    generate_movie_reviews()
    print("\nDone! Sample datasets created in data/ directory.")
