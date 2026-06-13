import os
import pickle
import numpy as np
import config
from sklearn.decomposition import TruncatedSVD
from lyric_features import build_tfidf_pipeline

cache_path = config.FEATURE_CACHE
print(f"Loading cache from {cache_path}...")
with open(cache_path, "rb") as f:
    data = pickle.load(f)

print("Cached keys:", list(data.keys()))
print("Audio features shape:", data["audio_features"].shape)
print("Mel images shape:", data["mel_images"].shape)
print("Lyric embeddings shape:", data["lyric_embeddings"].shape)

# Check if LSA needs to be added
if "tfidf_pipeline" not in data or data["lyric_embeddings"].shape[1] == 768:
    print("\nMigrating cache to include Lexical-Semantic Fusion (LSA)...")
    lyric_texts = data["lyric_texts"]
    
    if data["lyric_embeddings"].shape[1] > 768:
        print("Restoring lyric embeddings to 768 base sentence embeddings...")
        data["lyric_embeddings"] = data["lyric_embeddings"][:, :768]
        
    print("Fitting TF-IDF and TruncatedSVD on lyric texts...")
    tfidf_pipeline = build_tfidf_pipeline()
    X_tfidf = tfidf_pipeline.fit_transform(lyric_texts)
    
    svd = TruncatedSVD(n_components=128, random_state=config.RANDOM_STATE)
    X_lsa = svd.fit_transform(X_tfidf).astype(np.float32)
    
    # Concatenate LSA features to sentence embeddings
    data["lyric_embeddings"] = np.concatenate([data["lyric_embeddings"], X_lsa], axis=1)
    data["tfidf_pipeline"] = tfidf_pipeline
    data["svd_transformer"] = svd
    
    print("Saving migrated cache back to disk...")
    with open(cache_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("Migration complete! Fused Lyric embedding matrix shape:", data["lyric_embeddings"].shape)
else:
    print("\nCache is already fully migrated and up to date!")
