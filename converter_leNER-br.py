import spacy
from spacy.tokens import Doc, Span, DocBin
from pathlib import Path

def ler_conll(caminho):
    frases = []
    tokens = []
    tags = []

    with open(caminho, encoding="utf8") as f:
        for linha in f:
            linha = linha.strip()
            if linha == "":
                if tokens:
                    frases.append((tokens, tags))
                    tokens = []
                    tags = []
            else:
                partes = linha.split()
                tokens.append(partes[0])
                tags.append(partes[1])

    if tokens:
        frases.append((tokens, tags))

    return frases


def converter_para_spacy(pasta, nlp):
    db = DocBin()

    for arquivo in Path(pasta).glob("*.conll"):
        for tokens, tags in ler_conll(arquivo):
            doc = Doc(nlp.vocab, words=tokens)

            spans = []
            i = 0
            while i < len(tokens):
                tag = tags[i]
                if tag.startswith("B-"):
                    tipo = tag[2:]
                    inicio = i
                    i += 1
                    while i < len(tokens) and tags[i] == f"I-{tipo}":
                        i += 1
                    spans.append(Span(doc, inicio, i, label=tipo))
                else:
                    i += 1

            doc.ents = spans
            db.add(doc)

    return db


nlp = spacy.blank("pt")

print("Convertendo train...")
db_train = converter_para_spacy("lener_br/LeNER-Br/leNER-Br/train", nlp)
db_train.to_disk("lener_train.spacy")

print("Convertendo dev...")
db_dev = converter_para_spacy("lener_br/LeNER-Br/leNER-Br/dev", nlp)
db_dev.to_disk("lener_dev.spacy")

print("Convertendo test...")
db_test = converter_para_spacy("lener_br/LeNER-Br/leNER-Br/test", nlp)
db_test.to_disk("lener_test.spacy")

print("Concluído!")