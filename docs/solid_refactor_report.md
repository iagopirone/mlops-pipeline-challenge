# Relatório de Refatoração SOLID dos Workers

Projeto MLOps Pipeline Challenge



## 1. Objetivo do documento

Este documento explica as mudanças realizadas na refatoração dos cinco workers do pipeline de MLOps, relacionando cada alteração aos princípios SOLID estudados no material de referência. O objetivo da refatoração foi reduzir acoplamento, separar responsabilidades, facilitar testes, permitir extensão por abstrações e tornar o código mais compreensível para manutenção futura.

A refatoração manteve o comportamento funcional dos workers: as mesmas filas continuam sendo usadas, os eventos continuam sendo validados pelos modelos Pydantic, e o fluxo geral do pipeline permanece data.build -> train.run -> infer.request -> infer.result -> label.task -> data.build. A diferença principal está na organização interna do código.



## 2. Princípios SOLID usados como referência











## 3. Nova organização arquitetural

A refatoração introduziu uma divisão em camadas. Essa divisão foi aplicada de maneira consistente nos cinco workers.



## 4. Novo arquivo compartilhado: solid_runtime.py

Foi criado o arquivo src/workers/solid_runtime.py para centralizar abstrações e adapters comuns. Esse arquivo reduz duplicação entre workers e cria contratos reutilizáveis para dependências externas.



# Exemplo de mudança conceitual

# Antes: cada worker tinha seu próprio main(), on_message(), ack/nack e tratamento de erro.

# Depois: o RabbitMqWorkerApp gerencia o ciclo RabbitMQ e chama apenas o handler de negócio.



app = RabbitMqWorkerApp(

    worker_name="Data Worker Real",

    input_queue=DATA_BUILD_QUEUE,

    queues_to_declare=QUEUES,

    handler=build_handler(),

)

app.start()



## 5. Mudanças globais aplicadas aos cinco workers



## 6. Refatoração do Collect Worker

Responsabilidade original: consumir q.infer.result, verificar baixa confiança, salvar candidato e publicar q.label.task quando necessário.



Resultado arquitetural: o Collect Worker ficou responsável apenas por coordenar a coleta de candidatos. A decisão de criar tarefa, a criação do evento, a cópia da imagem e o armazenamento foram separados em colaboradores substituíveis.

## 7. Refatoração do Oracle Annotation Worker

Responsabilidade original: consumir q.label.task, encontrar o label oracle, copiar imagem e label para data/raw, registrar anotação e publicar q.data.build.



Resultado arquitetural: o Oracle passou a ser uma composição de busca de label, armazenamento da amostra anotada, criação do registro de anotação e publicação do novo evento de build. Isso facilita trocar a simulação por uma ferramenta real de anotação no futuro.

## 8. Refatoração do Data Worker

Responsabilidade original: consumir q.data.build, calcular progresso de anotações, rodar prep_data.py, contar splits, escrever metadata.json, publicar q.train.run e atualizar estado local.



Resultado arquitetural: o Data Worker ficou mais modular. É possível substituir o builder do dataset, o tracker de progresso, o mecanismo de persistência ou o inspetor de dataset sem reescrever o caso de uso principal.

## 9. Refatoração do Train Worker

Responsabilidade original: consumir q.train.run, descobrir checkpoint base, rodar train.py, extrair mAP50, aplicar gate, registrar artefatos, atualizar production.json e publicar q.model.promoted.



Resultado arquitetural: o Train Worker ficou preparado para extensão. Um novo gate de qualidade, outro registry de modelos ou outro executor de treino pode ser introduzido implementando os protocolos correspondentes, sem alterar o fluxo principal.

## 10. Refatoração do Inference Worker

Responsabilidade original: consumir q.infer.request, carregar/recarregar modelo ativo, ler imagem com OpenCV, rodar Detector, normalizar detecções, salvar resultado e publicar q.infer.result.



Resultado arquitetural: a inferência deixou de depender de estado global espalhado. O modelo ativo, a leitura de imagem, o armazenamento e a publicação foram separados, tornando o worker mais testável e extensível.

## 11. Como cada princípio SOLID aparece na refatoração

### 11.1 SRP - Single Responsibility Principle

O SRP foi o princípio mais aplicado. Antes, as funções on_message tinham muitos motivos para mudar: mudança no formato da mensagem, mudança na regra de negócio, mudança no mecanismo de persistência, mudança no RabbitMQ ou mudança na forma de tratamento de erro. Depois, cada uma dessas responsabilidades foi para uma classe própria.



### 11.2 OCP - Open-Closed Principle

O OCP foi aplicado ao transformar comportamentos que podem variar em objetos substituíveis. Assim, novas políticas, novos stores ou novos executores podem ser adicionados sem alterar o caso de uso principal.



### 11.3 LSP - Liskov Substitution Principle

O LSP aparece porque as implementações concretas respeitam contratos pequenos definidos por Protocol. Por exemplo, qualquer implementação de QueuePublisher que tenha publish(channel, queue, message) pode substituir RabbitMqPublisher sem quebrar os casos de uso. O mesmo vale para ProcessRunner, ImageReader, JsonDocumentStore e outros.



### 11.4 ISP - Interface Segregation Principle

O ISP foi aplicado criando protocolos pequenos e específicos. Em vez de uma interface genérica para tudo que um worker faz, cada dependência expõe apenas os métodos necessários. Isso evita que uma classe implemente métodos que não usa.



### 11.5 DIP - Dependency Inversion Principle

O DIP foi aplicado ao fazer os casos de uso dependerem de abstrações. Por exemplo, BuildDatasetUseCase não sabe se o dataset é criado por subprocess, Airflow ou outro mecanismo; ele depende de DatasetBuilder. TrainAndPromoteModelUseCase não sabe como o modelo é registrado; ele depende de ModelArtifactRegistry. RunInferenceUseCase não sabe como a imagem é lida; ele depende de ImageReader.



## 12. Comportamento preservado

Apesar da mudança estrutural, a refatoração preserva o comportamento esperado dos workers:

Data Worker continua consumindo q.data.build e publicando q.train.run.

Train Worker continua consumindo q.train.run, treinando, aplicando gate e publicando q.model.promoted quando aprovado.

Inference Worker continua consumindo q.infer.request e publicando q.infer.result.

Collect Worker continua consumindo q.infer.result e publicando q.label.task quando min_conf fica abaixo do threshold.

Oracle Annotation Worker continua consumindo q.label.task, reinjetando imagem + label em data/raw e publicando q.data.build.

A validação das mensagens continua sendo feita pelos modelos Pydantic já existentes.

As filas RabbitMQ principais não foram renomeadas.

## 13. Trade-offs da refatoração



## 14. Resumo final das mudanças



## 15. Como explicar esta refatoração em uma apresentação ou code review

Uma forma simples de explicar é:

"Antes, cada worker fazia tudo dentro do próprio arquivo: recebia mensagem, validava, executava a regra, salvava arquivos, publicava eventos e cuidava de ack/nack. A refatoração separou essas responsabilidades. Agora o runtime cuida do RabbitMQ, o handler cuida da entrada, o use case cuida da regra principal, e as dependências externas são injetadas por abstrações. Isso aplica SRP, OCP, ISP e DIP, além de tornar as substituições mais seguras pelo LSP."

## 16. Referências usadas

SOLID.pdf enviado pelo usuário: definições e exemplos de SRP, OCP, LSP, ISP e DIP.

Workers originais enviados pelo usuário: data_worker_real.py, train_worker_real.py, infer_worker_real.py, collect_worker_real.py e oracle_annotation_worker.py.

Arquivos refatorados entregues no pacote solid_refactor_workers.zip: solid_runtime.py e os cinco workers reorganizados.