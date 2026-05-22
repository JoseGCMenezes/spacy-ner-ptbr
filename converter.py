from datasets import load_dataset # importar função do huggingface
import spacy
from spacy.tokens import Doc, DocBin, Span # importar estruturas de dados

def converter(split):
    ds = load_dataset('unimelb-nlp/wikiann', 'pt') #ds<- DatasetDict(dicionário que contém partes de treino, validação e teste)
    nlp = spacy.blank("pt")
    db = DocBin()

    labels = ds[split].features['ner_tags'].feature.names # reconverte as legendas de número a texto

    for exemplo in ds[split]: #para cada parte do dicionário, baixar e tokenizar os dados
        tokens = exemplo['tokens'] # os exemplos possoem as frases e as tags(legendas) 
        ner_tags = exemplo['ner_tags'] # as tags são guardadas na fomr de numeros de 0 a 6 para conservar memória
        

        doc = Doc(nlp.vocab, words=tokens) # cria a estrutura doc
        spans = [] #cria a lista que conterá as partições
        i = 0
        while i < len(tokens):
            tag = labels[ner_tags[i]] #guarda a lista de legendas em texto
            if tag.startswith("B-"):
                tipo = tag[2:]
                inicio = i
                i += 1
                while i < len(tokens) and labels[ner_tags[i]] == f"I-{tipo}":
                    i += 1
                spans.append(Span(doc, inicio, i, label=tipo)) # guarda na lista de partições a partição necessária e sua legenda
            else:
                i += 1

        doc.ents = spans #guarda no doc as partições
        db.add(doc)

    db.to_disk(f"./{split}.spacy") #salva em documento .spacy
    print(f"{split}: {len(ds[split])} exemplos salvos em {split}.spacy")

converter("train")
converter("validation")
converter("test")