"""
Загрузка и обработка англо-русских пар фраз
"""

import requests
import zipfile
import io
import re
import unicodedata
from collections import Counter
import torch
from torch.utils.data import Dataset, DataLoader
import random


class Vocabulary:
    """Словарь для токенизации"""
    
    def __init__(self):
        self.word2idx = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2, '<UNK>': 3}
        self.idx2word = {0: '<PAD>', 1: '<SOS>', 2: '<EOS>', 3: '<UNK>'}
        self.word_count = {}
        self.n_words = 4  # Считаем специальные токены
    
    def add_sentence(self, sentence):
        """Добавить предложение в словарь"""
        for word in sentence.split(' '):
            self.add_word(word)
    
    def add_word(self, word):
        """Добавить слово в словарь"""
        if word not in self.word2idx:
            self.word2idx[word] = self.n_words
            self.idx2word[self.n_words] = word
            self.word_count[word] = 1
            self.n_words += 1
        else:
            self.word_count[word] += 1


def unicode_to_ascii(s):
    """Преобразование Unicode в ASCII"""
    return ''.join(
        c for c in unicodedata.normalize('NFD', s)
        if unicodedata.category(c) != 'Mn'
    )


def normalize_english(s):
    """Нормализация английского текста"""
    s = unicode_to_ascii(s.lower().strip())
    s = re.sub(r"([.!?])", r" \1", s)
    s = re.sub(r"[^a-zA-Z.!?]+", r" ", s)
    s = re.sub(r"\s+", r" ", s).strip()
    return s


def normalize_russian(s):
    """Нормализация русского текста"""
    s = s.lower().strip()
    s = re.sub(r"([.!?])", r" \1", s)
    s = re.sub(r"[^а-яё.!?\s]+", r" ", s)
    s = re.sub(r"\s+", r" ", s).strip()
    return s


def download_data():
    """
    Загрузка англо-русских пар с manythings.org
    
    Returns:
        список пар (английский, русский)
    """
    print("Загрузка данных с manythings.org...")
    
    url = "https://www.manythings.org/anki/rus-eng.zip"
    
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        # Распаковка zip
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            # Читаем файл rus.txt
            with z.open('rus.txt') as f:
                lines = f.read().decode('utf-8').strip().split('\n')
        
        print(f"✅ Загружено {len(lines)} пар фраз")
        
        return lines
        
    except Exception as e:
        print(f"❌ Ошибка загрузки: {e}")
        print("Используем примеры данных...")
        
        # Примеры данных для локального тестирования
        examples = [
            "Hello.\tПривет.",
            "How are you?\tКак дела?",
            "Thank you.\tСпасибо.",
            "Good morning.\tДоброе утро.",
            "I love you.\tЯ люблю тебя.",
            "What is your name?\tКак тебя зовут?",
            "Nice to meet you.\tПриятно познакомиться.",
            "See you later.\tУвидимся позже.",
            "Have a nice day.\tХорошего дня.",
            "I'm fine.\tУ меня всё хорошо."
        ]
        
        return examples


def parse_line(line):
    """Парсинг строки формата: английский TAB русский TAB атрибуция"""
    parts = line.split('\t')
    if len(parts) >= 2:
        eng = normalize_english(parts[0])
        rus = normalize_russian(parts[1])
        return eng, rus
    return None, None


def load_data(max_length=10, min_length=3, max_samples=50000):
    """
    Загрузка и фильтрация данных
    
    Args:
        max_length: максимальная длина предложения (в словах)
        min_length: минимальная длина предложения
        max_samples: максимальное количество примеров
    
    Returns:
        список пар (английский, русский)
    """
    lines = download_data()
    
    pairs = []
    for line in lines:
        eng, rus = parse_line(line)
        
        if eng and rus:
            # Фильтрация по длине
            eng_len = len(eng.split())
            rus_len = len(rus.split())
            
            if (min_length <= eng_len <= max_length and 
                min_length <= rus_len <= max_length):
                pairs.append((eng, rus))
    
    # Ограничиваем количество
    if len(pairs) > max_samples:
        pairs = random.sample(pairs, max_samples)
    
    print(f"\\nФильтрация завершена:")
    print(f"  Длина предложений: {min_length}-{max_length} слов")
    print(f"  Итого пар: {len(pairs)}")
    
    return pairs


def create_vocabularies(pairs):
    """Создание словарей для английского и русского"""
    
    print("\\nСоздание словарей...")
    
    eng_vocab = Vocabulary()
    rus_vocab = Vocabulary()
    
    for eng, rus in pairs:
        eng_vocab.add_sentence(eng)
        rus_vocab.add_sentence(rus)
    
    print(f"  Английских слов: {eng_vocab.n_words}")
    print(f"  Русских слов: {rus_vocab.n_words}")
    
    return eng_vocab, rus_vocab


def sentence_to_indices(sentence, vocab):
    """Преобразование предложения в индексы"""
    indices = [vocab.word2idx.get(word, vocab.word2idx['<UNK>']) 
               for word in sentence.split()]
    return indices


class TranslationDataset(Dataset):
    """Dataset для пар переводов"""
    
    def __init__(self, pairs, eng_vocab, rus_vocab):
        self.pairs = pairs
        self.eng_vocab = eng_vocab
        self.rus_vocab = rus_vocab
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        eng, rus = self.pairs[idx]
        
        # Преобразуем в индексы
        eng_indices = sentence_to_indices(eng, self.eng_vocab)
        rus_indices = sentence_to_indices(rus, self.rus_vocab)
        
        # Добавляем <SOS> и <EOS>
        eng_indices = [self.eng_vocab.word2idx['<SOS>']] + eng_indices + [self.eng_vocab.word2idx['<EOS>']]
        rus_indices = [self.rus_vocab.word2idx['<SOS>']] + rus_indices + [self.rus_vocab.word2idx['<EOS>']]
        
        return torch.tensor(eng_indices), torch.tensor(rus_indices)


def collate_fn(batch):
    """Функция для создания батчей с padding"""
    
    # Сортируем по длине для pack_padded_sequence
    batch = sorted(batch, key=lambda x: len(x[0]), reverse=True)
    
    src_batch = [item[0] for item in batch]
    tgt_batch = [item[1] for item in batch]
    
    # Padding
    src_lengths = [len(s) for s in src_batch]
    tgt_lengths = [len(t) for t in tgt_batch]
    
    # Pad source
    max_src_len = max(src_lengths)
    src_padded = torch.zeros(len(src_batch), max_src_len, dtype=torch.long)
    for i, seq in enumerate(src_batch):
        src_padded[i, :len(seq)] = seq
    
    # Pad target
    max_tgt_len = max(tgt_lengths)
    tgt_padded = torch.zeros(len(tgt_batch), max_tgt_len, dtype=torch.long)
    for i, seq in enumerate(tgt_batch):
        tgt_padded[i, :len(seq)] = seq
    
    return src_padded, tgt_padded, src_lengths, tgt_lengths


def create_dataloaders(max_length=10, max_samples=50000, batch_size=64, val_split=0.1):
    """
    Создание DataLoader'ов для обучения и валидации
    
    Returns:
        train_loader, val_loader, eng_vocab, rus_vocab
    """
    # Загружаем данные
    pairs = load_data(max_length=max_length, max_samples=max_samples)
    
    # Создаем словари
    eng_vocab, rus_vocab = create_vocabularies(pairs)
    
    # Разделяем на train/val
    random.shuffle(pairs)
    val_size = int(len(pairs) * val_split)
    train_pairs = pairs[val_size:]
    val_pairs = pairs[:val_size]
    
    print(f"\\nРазделение данных:")
    print(f"  Train: {len(train_pairs)}")
    print(f"  Val: {len(val_pairs)}")
    
    # Создаем датасеты
    train_dataset = TranslationDataset(train_pairs, eng_vocab, rus_vocab)
    val_dataset = TranslationDataset(val_pairs, eng_vocab, rus_vocab)
    
    # DataLoader'ы
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader, eng_vocab, rus_vocab


def show_examples(pairs, n=5):
    """Показать примеры пар"""
    
    print("\\n" + "="*70)
    print("ПРИМЕРЫ ПАР ПЕРЕВОДОВ")
    print("="*70)
    
    for i, (eng, rus) in enumerate(random.sample(pairs, min(n, len(pairs)))):
        print(f"\\n{i+1}. English: {eng}")
        print(f"   Russian: {rus}")
    
    print("="*70)


if __name__ == "__main__":
    # Тестирование
    print("Тестирование загрузки данных\\n")
    
    # Загружаем пары
    pairs = load_data(max_length=10, max_samples=1000)
    
    # Показываем примеры
    show_examples(pairs, n=5)
    
    # Создаем словари
    eng_vocab, rus_vocab = create_vocabularies(pairs)
    
    # Создаем DataLoader'ы
    train_loader, val_loader, eng_vocab, rus_vocab = create_dataloaders(
        max_length=10,
        max_samples=1000,
        batch_size=32
    )
    
    # Проверяем батч
    src, tgt, src_lens, tgt_lens = next(iter(train_loader))
    print(f"\\nПример батча:")
    print(f"  Source shape: {src.shape}")
    print(f"  Target shape: {tgt.shape}")
    print(f"  Source lengths: {src_lens[:5]}")
    print(f"  Target lengths: {tgt_lens[:5]}")