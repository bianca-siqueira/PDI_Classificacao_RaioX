# PDI_Classificacao_RaioX · PulmoScan enxuto

Frontend PulmoScan com o logo e a paleta propostos, conectado ao treinamento TensorFlow/MobileNetV2 desenvolvido pelo grupo. São **10 arquivos de código, configuração e documentação**, dos quais apenas **dois são Python**. O ambiente virtual e os arquivos de modelo são criados separadamente.

A base declarada no README original do grupo é a [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database/data). Imagens e pesos não estão incluídos nesta entrega.

## Arquivos para colocar no GitHub

```text
main.py              treinamento do grupo, com correções pontuais
app.py               backend: API, processamento e conexão com o modelo
web/
  index.html         páginas da interface
  styles.css         identidade visual e layout responsivo
  app.js             interação com o backend
  logo.svg           logo PulmoScan
requirements.txt     dependências da interface e da API
INICIAR.bat          iniciador para Windows
README.md            estas instruções
.gitignore           evita publicar base, pesos e ambiente virtual
```

Envie o conteúdo desta pasta para a raiz de uma nova branch do repositório. O main.py continua na raiz, junto do app.py. Abra um Pull Request para revisar as alterações com o grupo.

## Rodar a interface

Com Python 3.11, 3.12 ou 3.13 instalado, execute **INICIAR.bat** e abra **http://127.0.0.1:8001**. O iniciador procura o Python pelo launcher `py` e pelo comando `python`. Mantenha a janela do servidor aberta; Ctrl+C encerra. Na primeira execução, ele cria o ambiente e instala as dependências pela internet. Quando encontra um modelo em `models`, também verifica a instalação do TensorFlow. Se o servidor com modelo já estiver em execução na porta 8001, abre a página existente.

### Pelo PowerShell

Abra o PowerShell na pasta que contém `app.py` e `requirements.txt`. Execute **um comando por vez** e aguarde cada um terminar antes de continuar.

1. Confira o Python disponível:

```powershell
python --version
```

No computador usado para verificar a instalação, esse comando encontrou **Python 3.13.2**. O comando `py -3.12` falhou porque essa versão não estava instalada ou registrada no launcher.

2. Crie o ambiente virtual usando o Python instalado:

```powershell
python -m venv .venv
```

3. Depois que a criação terminar sem erro, instale as dependências:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

4. Inicie a aplicação:

```powershell
.\.venv\Scripts\python.exe app.py
```

5. Abra **http://127.0.0.1:8001** no navegador e mantenha o PowerShell aberto. Para encerrar o servidor, pressione **Ctrl+C**. Em outras execuções, com o ambiente já preparado, basta repetir o comando da etapa 4 ou executar `INICIAR.bat`.

### Erros de instalação mais comuns

**"No suitable Python runtime found" ao executar `py -3.12`:** confira `python --version` e use `python -m venv .venv` com Python 3.11 a 3.13. Uma instalação acessível por `python` pode não estar registrada no launcher `py`.

**".venv\\Scripts\\python.exe não é reconhecido":** a criação do ambiente virtual não terminou com sucesso ou o PowerShell está em outra pasta. Volte à pasta que contém `app.py`, execute `python -m venv .venv` e continue somente após esse comando terminar sem erro. Você pode conferir o arquivo criado com:

```powershell
Test-Path .\.venv\Scripts\python.exe
```

O resultado deve ser `True`. Se aparecer `False`, confira a mensagem do comando que cria o ambiente antes de tentar instalar as dependências.

### Linux/macOS e outra porta

Linux/macOS: use `python3 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt` e `.venv/bin/python app.py`. Outra porta: `python app.py --port 8002`.

A interface permite upload PNG/JPEG de 8 bits até 12 MB, CLAHE, equalização global, histogramas, comparação de arquivos, observações, registros de sessão e exportação JSON. O exemplo sintético demonstra processamento e não recebe classificação.

**Armazenamento:** as imagens são processadas em memória; não são arquivadas no servidor. Não há banco de dados próprio. Os registros usam sessionStorage do navegador; exporte JSON para preservá-los.

## Classificação já preparada neste computador

Na pasta local em Downloads, o TensorFlow já foi instalado e os arquivos `models/best_model.keras` e `models/best_model.json` já foram colocados no lugar. Execute **INICIAR.bat** e acesse **http://127.0.0.1:8001/#analise**. Envie uma radiografia PNG/JPEG e clique em **Classificar com modelo**. O exemplo sintético serve somente para testar o processamento.

O modelo MobileNetV2 foi treinado em 30/11/2026 com **800 imagens reais**, 200 por classe: 560 de treino, 120 de validação e 120 de teste. Foram concluídas 15 épocas, restaurando os pesos da menor perda de validação. No teste dessa amostra, acertou 100 de 120 imagens (83,3%). Esse resultado não demonstra validação clínica ou generalização para outras bases.

Os relatórios desse treinamento estão em `models/history.json` e `models/test_metrics.json`. Os pesos e os relatórios ficam fora do Git pelo `.gitignore`. O ZIP do código não inclui o modelo; para instalar em outro computador, copie o par `.keras`/`.json` para `models`, ou treine novamente seguindo a seção abaixo.

## Usar o modelo das meninas

O treinamento permanece em **main.py**, com MobileNetV2/ImageNet congelada, pooling, Dropout 0,3, quatro saídas e parada antecipada. Foram corrigidos os nomes das pastas/arquivos, a semente da amostragem e a normalização para [-1,1]. Treinamento e inferência compartilham a função de pré-processamento do app.py.

Extraia a base nesta estrutura, ao lado do main.py:

```text
Dataset_PDI/
  Covid/             arquivos COVID-*.png
  Normal/            arquivos Normal-*.png
  Outros/            arquivos Lung_Opacity-*.png
  Pneumonia_Viral/   arquivos Viral Pneumonia-*.png
```

Instale as dependências opcionais do treinamento e execute:

```powershell
.\.venv\Scripts\python.exe -m pip install "tensorflow>=2.16,<2.22" "pandas>=2.2,<4" "scikit-learn>=1.5,<2"
.\.venv\Scripts\python.exe main.py
```

O padrão seleciona **200 imagens únicas por classe** e divide em 70% treino, 15% validação e 15% teste. QUANTIDADE_CLASSE e epocas podem ser ajustadas no início do main.py. São removidas cópias exatas entre as imagens selecionadas antes da divisão; não é feita auditoria completa de todas as imagens da base nesta versão. O treinamento carrega essa amostra em RAM e pode demorar, especialmente em CPU.

O main.py cria automaticamente:

- `models/best_model.keras`: modelo treinado;
- `models/best_model.json`: ordem das classes e configuração da entrada;
- `models/divisao.csv`: amostra selecionada e suas partições.

Reinicie INICIAR.bat após treinar. A interface libera a classificação em quatro classes e o Grad-CAM. Para usar um modelo treinado em outra máquina, copie o par best_model.keras/best_model.json gerado por esta versão para models e instale TensorFlow no ambiente da interface.

A ordem original do grupo é mantida: **Covid, Normal, Outros, Viral Pneumonia**. Na interface: **COVID-19, Normal, Outros, Pneumonia viral**. Um modelo antigo sem os metadados deve ser adaptado e ter seu pré-processamento conferido antes de uso; o arquivo .keras isolado não é carregado.

## Escopo desta entrega

Esta versão concentra o backend em app.py e mantém as funções do treinamento original em main.py. Foram retirados a alternativa PyTorch/EfficientNet, o notebook Colab, os módulos separados de treinamento/auditoria, os relatórios auxiliares e a Central de IA de comparação de experimentos. O frontend continua conectado ao processamento real e ao classificador Keras opcional.

Outros corresponde a Lung_Opacity, não a todas as demais doenças. Não há IDs de paciente para garantir independência entre treino e teste. Nenhum modelo treinado em radiografias reais está incluído. Os escores não são probabilidades clínicas calibradas e o Grad-CAM não confirma localização de lesões. Projeto acadêmico, sem validação clínica.

## Verificação desta versão

Em 30/11/2026, quatro testes de integração passaram: leitura das quatro pastas e deduplicação da amostra, pré-processamento compartilhado, frontend/API e treinamento técnico de uma época com salvamento, recarga e Grad-CAM. Foram usadas imagens aleatórias e pesos iniciais sem ImageNet no teste de treinamento, descartados ao terminar. Também foram verificadas a sintaxe JavaScript/Python e a execução da interface bloqueando as bibliotecas de treinamento. Esses testes validam funcionamento, não desempenho clínico.
