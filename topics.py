from bertopic import BERTopic
from data_prep import load_reviews

docs = load_reviews()["clean_text"].tolist()
topic_model = BERTopic(nr_topics=18, calculate_probabilities=True)
topics, probs = topic_model.fit_transform(docs)
print(topic_model.get_topic_info().head(20))
topic_model.visualize_topics().write_html("topic_map.html")
