# Improved Seq2Seq Chatbot with Better Response Generation
# Data source: https://www.kaggle.com/datasets/kreeshrajani/3k-conversations-dataset-for-chatbot/data

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from tqdm import tqdm
import pickle
import re
from collections import Counter
import random
import numpy as np

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ============================================================
# 1. DATA LOADING AND PREPROCESSING (IMPROVED)
# ============================================================

def preprocess_text(text):
    """
    Better text preprocessing to improve response quality
    """
    if pd.isna(text):
        return ""
    
    text = str(text).lower().strip()
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s\?\!\.\,\']', '', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove very short or very long responses (likely noise)
    if len(text.split()) < 2 or len(text.split()) > 25:
        return ""
    
    return text

print("📂 Loading conversation dataset...")
df = pd.read_csv("conversation.csv")

# Enhanced data cleaning
print("🧹 Preprocessing text data...")
df["question"] = df["question"].apply(preprocess_text)
df["answer"] = df["answer"].apply(preprocess_text)

# Remove empty entries and duplicates
df = df[(df["question"] != "") & (df["answer"] != "")].reset_index(drop=True)
df = df.drop_duplicates(subset=['question', 'answer']).reset_index(drop=True)

print(f"✅ Dataset size after cleaning: {len(df)} conversations")

# ============================================================
# 2. VOCABULARY BUILDING (IMPROVED)
# ============================================================

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"

def build_vocab(df, min_freq=3, max_vocab=10000):
    """
    Build vocabulary with better filtering for quality responses
    """
    token_counter = Counter()
    
    for q, a in zip(df["question"], df["answer"]):
        token_counter.update(q.split())
        token_counter.update(a.split())
    
    # Get most common tokens within frequency threshold
    common_tokens = [token for token, freq in token_counter.most_common() 
                    if freq >= min_freq][:max_vocab-4]  # Leave space for special tokens
    
    vocab = {tok: i for i, tok in enumerate([PAD, BOS, EOS, UNK] + common_tokens)}
    inv_vocab = {i: tok for tok, i in vocab.items()}
    
    print(f"📊 Vocabulary size: {len(vocab)}")
    return vocab, inv_vocab

# Build vocabulary
VOCAB_PATH = "vocab_improved.pkl"
if os.path.exists(VOCAB_PATH):
    with open(VOCAB_PATH, 'rb') as f:
        vocab, inv_vocab = pickle.load(f)
else:
    vocab, inv_vocab = build_vocab(df)
    with open(VOCAB_PATH, 'wb') as f:
        pickle.dump((vocab, inv_vocab), f)

vocab_size = len(vocab)

def encode_sentence(sentence, vocab, max_len=20):
    """Encode with better handling"""
    tokens = [vocab.get(tok, vocab[UNK]) for tok in sentence.split()]
    return tokens[:max_len-2]  # Leave space for BOS/EOS

def decode_tokens(tokens, inv_vocab):
    """Decode with post-processing to improve readability"""
    words = []
    for token in tokens:
        if token not in (vocab[PAD], vocab[BOS], vocab[EOS], vocab[UNK]):
            word = inv_vocab[token]
            # Avoid repetition
            if not words or word != words[-1]:
                words.append(word)
    
    return " ".join(words)

# ============================================================
# 3. DATASET CLASS (SIMPLIFIED BUT EFFECTIVE)
# ============================================================

class ConversationDataset(Dataset):
    def __init__(self, df, vocab, max_len=25):
        self.vocab = vocab
        self.max_len = max_len
        self.questions = []
        self.answers = []
        
        for q, a in zip(df["question"], df["answer"]):
            q_tokens = encode_sentence(q, vocab, max_len)
            a_tokens = encode_sentence(a, vocab, max_len)
            
            if len(q_tokens) > 0 and len(a_tokens) > 0:
                self.questions.append(q_tokens)
                self.answers.append(a_tokens)
        
        print(f"✅ Dataset prepared with {len(self.questions)} sequences")

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        q = [self.vocab[BOS]] + self.questions[idx] + [self.vocab[EOS]]
        a = [self.vocab[BOS]] + self.answers[idx] + [self.vocab[EOS]]
        
        # Pad to max length
        q = q[:self.max_len] + [self.vocab[PAD]] * max(0, self.max_len - len(q))
        a = a[:self.max_len] + [self.vocab[PAD]] * max(0, self.max_len - len(a))
        
        return torch.tensor(q, dtype=torch.long), torch.tensor(a, dtype=torch.long)

# ============================================================
# 4. SIMPLIFIED BUT EFFECTIVE MODEL
# ============================================================

class ImprovedChatbot(nn.Module):
    """
    Simplified model focused on generating coherent responses
    """
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, num_layers=2, dropout=0.3):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        
        # Embeddings
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=vocab[PAD])
        self.dropout = nn.Dropout(dropout)
        
        # Encoder-Decoder
        self.encoder = nn.LSTM(embed_dim, hidden_dim, num_layers, 
                              batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.decoder = nn.LSTM(embed_dim, hidden_dim, num_layers,
                              batch_first=True, dropout=dropout if num_layers > 1 else 0)
        
        # Attention mechanism
        self.attention = nn.Linear(hidden_dim * 2, hidden_dim)
        self.context_combine = nn.Linear(hidden_dim * 2, hidden_dim)
        
        # Output layers
        self.out = nn.Linear(hidden_dim, vocab_size)
        
    def forward(self, src, trg):
        batch_size = src.size(0)
        
        # Encode
        src_emb = self.dropout(self.embedding(src))
        encoder_outputs, (hidden, cell) = self.encoder(src_emb)
        
        # Decode
        trg_emb = self.dropout(self.embedding(trg))
        decoder_outputs, _ = self.decoder(trg_emb, (hidden, cell))
        
        # Simple attention
        attention_weights = torch.bmm(decoder_outputs, encoder_outputs.transpose(1, 2))
        attention_weights = F.softmax(attention_weights, dim=2)
        
        context = torch.bmm(attention_weights, encoder_outputs)
        combined = torch.cat([decoder_outputs, context], dim=2)
        attended = torch.tanh(self.context_combine(combined))
        
        output = self.out(attended)
        return output
    
    def generate_response(self, src, max_len=20, temperature=0.8):
        """
        Generate response with temperature sampling for more natural responses
        """
        self.eval()
        with torch.no_grad():
            batch_size = src.size(0)
            
            # Encode
            src_emb = self.embedding(src)
            encoder_outputs, (hidden, cell) = self.encoder(src_emb)
            
            # Start decoding
            result = []
            input_token = torch.tensor([[vocab[BOS]]], device=src.device)
            
            for _ in range(max_len):
                # Decode one step
                dec_emb = self.embedding(input_token)
                decoder_output, (hidden, cell) = self.decoder(dec_emb, (hidden, cell))
                
                # Attention
                attention_weights = torch.bmm(decoder_output, encoder_outputs.transpose(1, 2))
                attention_weights = F.softmax(attention_weights, dim=2)
                context = torch.bmm(attention_weights, encoder_outputs)
                
                combined = torch.cat([decoder_output, context], dim=2)
                attended = torch.tanh(self.context_combine(combined))
                
                output = self.out(attended)
                
                # Temperature sampling for more natural responses
                logits = output.squeeze(1) / temperature
                probs = F.softmax(logits, dim=1)
                
                # Sample from top-k tokens to avoid repetition
                top_k = min(50, vocab_size)
                top_probs, top_indices = torch.topk(probs, top_k)
                top_probs = top_probs / top_probs.sum()
                
                # Sample
                sampled_idx = torch.multinomial(top_probs, 1)
                token = top_indices[0, sampled_idx].item()
                
                if token == vocab[EOS]:
                    break
                
                result.append(token)
                input_token = torch.tensor([[token]], device=src.device)
            
            return result

# ============================================================
# 5. TRAINING SETUP
# ============================================================

def train_model(model, train_loader, device, epochs=20):
    """Simplified training loop focused on convergence"""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab[PAD])
    
    best_loss = float('inf')
    patience = 0
    
    for epoch in range(epochs):
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for src, trg in pbar:
            src, trg = src.to(device), trg.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            output = model(src, trg[:, :-1])
            loss = criterion(output.reshape(-1, vocab_size), trg[:, 1:].reshape(-1))
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
        
        # Early stopping
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience = 0
            torch.save(model.state_dict(), "best_chatbot_v2.pth")
        else:
            patience += 1
            if patience >= 3:
                print("Early stopping!")
                break
    
    return model

# ============================================================
# 6. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Using device: {device}")
    
    # Create dataset
    dataset = ConversationDataset(df, vocab, max_len=25)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)
    
    # Model setup
    model = ImprovedChatbot(vocab_size)
    model = model.to(device)
    
    MODEL_PATH = "improved_chatbot_v2.pth"
    
    if os.path.exists(MODEL_PATH):
        print(f"✅ Loading model from {MODEL_PATH}")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    else:
        print("⏳ Training model...")
        model = train_model(model, train_loader, device, epochs=25)
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"💾 Model saved to {MODEL_PATH}")
    
    # ============================================================
    # 7. IMPROVED CHAT INTERFACE
    # ============================================================
    
    def chat_with_bot(user_input):
        """Generate improved chat response"""
        if not user_input.strip():
            return "Please say something!"
        
        # Preprocess
        processed = preprocess_text(user_input)
        if not processed:
            return "I didn't understand that. Could you try rephrasing?"
        
        # Encode
        tokens = encode_sentence(processed, vocab, max_len=23)
        if not tokens:
            return "Could you try saying that differently?"
        
        # Add special tokens and pad
        src_tokens = [vocab[BOS]] + tokens + [vocab[EOS]]
        src_tokens = src_tokens + [vocab[PAD]] * (25 - len(src_tokens))
        src = torch.tensor([src_tokens], device=device)
        
        # Generate response
        try:
            reply_tokens = model.generate_response(src, max_len=20, temperature=0.9)
            if not reply_tokens:
                return "I'm not sure how to respond to that."
            
            reply = decode_tokens(reply_tokens, inv_vocab)
            
            # Post-process response
            if not reply.strip():
                return "Let me think about that..."
            
            # Capitalize first letter and add punctuation if missing
            reply = reply.strip()
            if reply:
                reply = reply[0].upper() + reply[1:] if len(reply) > 1 else reply.upper()
                if reply[-1] not in '.!?':
                    reply += '.'
            
            return reply
            
        except Exception as e:
            return "Sorry, I had trouble generating a response. Could you try again?"
    
    print("\n" + "="*60)
    print("🤖 Improved Chatbot Ready!")
    print("Now with better response generation and reduced repetition")
    print("Type 'quit', 'exit', or 'bye' to end the conversation")
    print("="*60 + "\n")
    
    # Chat loop
    while True:
        try:
            user_input = input("You: ")
            
            if user_input.lower().strip() in {"quit", "exit", "bye", "stop"}:
                print("Bot: Goodbye! It was nice chatting with you! 👋")
                break
            
            response = chat_with_bot(user_input)
            print(f"Bot: {response}\n")
            
        except KeyboardInterrupt:
            print("\nBot: Goodbye! 👋")
            break
        except Exception as e:
            print(f"An error occurred: {e}")
            print("Please try again...")