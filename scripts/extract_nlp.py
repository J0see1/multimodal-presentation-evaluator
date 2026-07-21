import os
import json
import re
import string
import yake
import torch
import numpy as np
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load model globally to avoid reloading for every request
_sbert_model = None

def get_sbert_model():
    global _sbert_model
    if _sbert_model is None:
        _sbert_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    return _sbert_model

def clean_headers_footers(text):
    if not isinstance(text, str): return ""
    stops = [
        r"\b(?:institut teknologi sepuluh nopember|its)\b",
        r"\b(?:departemen sistem informasi|fakultas teknologi elektro dan informatika cerdas|fteic)\b",
        r"\b(?:tugas akhir|proposal tugas akhir|sidang tugas akhir)\b",
    ]
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        temp = line
        for pat in stops:
            temp = re.sub(pat, "", temp, flags=re.IGNORECASE).strip()
        temp = re.sub(r'^\d+$', '', temp)
        temp = re.sub(r'^(?:page|hal|halaman)\s*\d+$', '', temp, flags=re.IGNORECASE)
        temp = re.sub(r'^\d+\s*/\s*\d+$', '', temp)
        if len(temp.strip()) > 1:
            # we append the line with headers removed
            cleaned_lines.append(temp.strip())
    return '\n'.join(cleaned_lines)

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_ngrams(words, n):
    return set(tuple(words[i:i+n]) for i in range(len(words)-n+1))

def extract_nlp_features(output_dir, topic_input, progress_callback=None):
    """
    Ekstrak fitur Relevansi Topik dan Elaborasi Materi (Plus Features)
    """
    if progress_callback:
        progress_callback(0.10, "Memuat model NLP (SBERT)...")
        
    sbert_model = get_sbert_model()
    
    if progress_callback:
        progress_callback(0.30, "Membaca teks dari Audio dan Slide (OCR)...")
        
    # --- LOAD DATA ---
    # Audio transcript
    audio_path = os.path.join(output_dir, "audio_features.json")
    raw_segments = []
    if os.path.exists(audio_path):
        with open(audio_path, 'r', encoding='utf-8') as f:
            adata = json.load(f)
            if isinstance(adata, dict):
                raw_segments = adata.get('transcript', adata.get('transcription', []))
            elif isinstance(adata, list):
                raw_segments = adata
                
    full_speech_text = " ".join([seg.get('text', '') for seg in raw_segments]).strip()
    
    # Split into sentences for Elaboration
    speech_sentences = re.split(r'(?<=[.!?])\s+', full_speech_text)
    speech_sentences = [s.strip() for s in speech_sentences if len(s.split()) >= 3]
    
    # Split into chunks (~40 words) for Topic Relevance
    all_words = full_speech_text.split()
    speech_chunks = []
    for i in range(0, len(all_words), 40):
        speech_chunks.append(" ".join(all_words[i:i+40]))
        
    # OCR text
    ocr_path = os.path.join(output_dir, "paddle_ocr_feature.json")
    ocr_texts = []
    if os.path.exists(ocr_path):
        with open(ocr_path, 'r', encoding='utf-8') as f:
            odata = json.load(f)
            ocr_texts = [clean_headers_footers(s.get('extracted_text', s.get('ocr_text', s.get('text', '')))) for s in odata]
            
    # Remove empty slide texts
    ocr_texts = [t.strip() for t in ocr_texts if t and len(t.strip()) > 5]
    
    # OCR bullets (for Elaboration)
    ocr_bullets = []
    for txt in ocr_texts:
        if not txt: continue
        lines = txt.split('\n')
        for line in lines:
            if len(line.split()) >= 3:
                ocr_bullets.append(line.strip())

    # Preprocess everything
    clean_speech_chunks = [preprocess_text(s) for s in speech_chunks if preprocess_text(s)]
    clean_speech_sentences = [preprocess_text(s) for s in speech_sentences if preprocess_text(s)]
    clean_ocr_slides = [preprocess_text(s) for s in ocr_texts if preprocess_text(s)]
    clean_ocr_bullets = [preprocess_text(s) for s in ocr_bullets if preprocess_text(s)]
    clean_topic = preprocess_text(topic_input)
    clean_full_speech = preprocess_text(full_speech_text)

    features = {
        "cosine_similarity_slide_speech": 0.0,
        "topic_similarity": 0.0,
        "keyphrase_overlap": 0.0,
        "abstract_slide_similarity": 0.0,
        "topic_deviation_rate": 0.0,
        "tfidf_lexical_similarity": 0.0,
        "jaccard_vocab_overlap": 0.0,
        "global_coherence": 0.0,
        "coverage_score": 0.0,
        "redundancy_ratio": 0.0,
        "expansion_ratio": 0.0,
        "type_token_ratio": 0.0,
        "novelty_rate": 0.0
    }

    if progress_callback:
        progress_callback(0.50, "Menghitung Relevansi Topik (SBERT & KeyBERT)...")

    # ==========================
    # 1. RELEVANSI TOPIK
    # ==========================
    if clean_speech_chunks:
        emb_segs = sbert_model.encode(clean_speech_chunks, convert_to_tensor=True)
        emb_topic = sbert_model.encode(clean_topic, convert_to_tensor=True) if clean_topic else None
        
        if emb_topic is not None:
            topic_sims = util.cos_sim(emb_topic, emb_segs)[0]
            top_k = min(5, len(topic_sims))
            top_scores, _ = torch.topk(topic_sims, k=top_k)
            features['topic_similarity'] = float(torch.mean(top_scores).item())
            
            num_deviated = torch.sum(topic_sims < 0.20).item()
            features['topic_deviation_rate'] = float(num_deviated / len(topic_sims))
            
            if clean_ocr_slides:
                emb_slides = sbert_model.encode(clean_ocr_slides, convert_to_tensor=True)
                ab_sl_sims = util.cos_sim(emb_topic, emb_slides)[0]
                features['abstract_slide_similarity'] = float(torch.mean(ab_sl_sims).item())
                
                # Slide-Speech
                slide_to_speech_sims = util.cos_sim(emb_slides, emb_segs)
                max_sim_per_slide, _ = torch.max(slide_to_speech_sims, dim=1)
                features['cosine_similarity_slide_speech'] = float(torch.mean(max_sim_per_slide).item())

    # Lexical Topik
    stop_words_id = set(["yang", "di", "ke", "dari", "dan", "untuk", "pada", "adalah", "dengan", "ini", "itu", "dalam", "saya", "kita", "kami", "akan"])
    kw_extractor = yake.KeywordExtractor(lan="id", n=1, dedupLim=0.9, top=20)
    
    if clean_full_speech and clean_topic:
        # Keyphrase Overlap
        kw_abstract = set([kw[0].lower() for kw in kw_extractor.extract_keywords(clean_topic)])
        speech_words = set(clean_full_speech.split())
        if len(kw_abstract) > 0:
            matched = sum(1 for kw in kw_abstract if kw in speech_words)
            features['keyphrase_overlap'] = matched / len(kw_abstract)
            
        # TF-IDF
        try:
            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform([clean_topic, clean_full_speech])
            features['tfidf_lexical_similarity'] = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
        except Exception:
            pass
            
        # Jaccard
        set_topic = set([w for w in clean_topic.split() if w not in stop_words_id and len(w) > 2])
        set_speech = set([w for w in speech_words if w not in stop_words_id and len(w) > 2])
        if len(set_topic.union(set_speech)) > 0:
            features['jaccard_vocab_overlap'] = len(set_topic.intersection(set_speech)) / len(set_topic.union(set_speech))

    if progress_callback:
        progress_callback(0.80, "Menghitung Elaborasi Materi (Coherence & Coverage)...")

    # ==========================
    # 2. ELABORASI MATERI
    # ==========================
    speech_words_list = clean_full_speech.split()
    slide_words_list = " ".join(clean_ocr_bullets).split()
    
    if len(speech_words_list) > 0:
        unique_speech = set(speech_words_list)
        features['type_token_ratio'] = len(unique_speech) / len(speech_words_list)
        
        if len(slide_words_list) > 0:
            features['expansion_ratio'] = len(speech_words_list) / len(slide_words_list)
            unique_slide = set(slide_words_list)
            novel_words = unique_speech - unique_slide
            features['novelty_rate'] = len(novel_words) / len(unique_speech)
            
            # Redundancy Ratio (4-gram)
            speech_4grams = get_ngrams(speech_words_list, 4)
            slide_4grams = get_ngrams(slide_words_list, 4)
            if len(speech_4grams) > 0:
                overlap = speech_4grams.intersection(slide_4grams)
                features['redundancy_ratio'] = len(overlap) / len(speech_4grams)
                
        # Coverage Score
        if clean_topic:
            kw_abstract_elab = set([kw[0].lower() for kw in kw_extractor.extract_keywords(clean_topic)])
            if len(kw_abstract_elab) > 0:
                matched_elab = sum(1 for kw in kw_abstract_elab if kw in unique_speech)
                features['coverage_score'] = matched_elab / len(kw_abstract_elab)
                
        # Global Coherence
        if len(clean_speech_sentences) > 1:
            emb_sents = sbert_model.encode(clean_speech_sentences, convert_to_tensor=True)
            cos_matrix = util.cos_sim(emb_sents[:-1], emb_sents[1:])
            diag = torch.diagonal(cos_matrix)
            features['global_coherence'] = float(torch.mean(diag).item())

    # Round all to 4 decimals
    for k, v in features.items():
        features[k] = round(v, 4)

    if progress_callback:
        progress_callback(1.0, "Ekstraksi NLP Selesai!")

    return features
