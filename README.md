# TODO

[x] finilize tools for gaia-agent
[x] finalize gaia-agent and inference function
[x] parse all doc in dataset forahead and paste as additional context to have to use cases (check if them not to big, if yes, maybe save localy and do file search on them or add rag tool)
[x] update inference to take additional context and image
[x] write evaluation script for agent one run
[x] add script to split dataset on train and val

[ ] setup Codex/ Cursor
    - can help in architecture design
    - write mediu code, commits, tests
    - code review
    Tips:
        - use AGENTS.md to define some standart rule for your project
        - use Codex /review command
        - use Codex /compact to summarize the chat
        - ask agent to make plan first
        - define the general flow you do on the project (prompt improver, code reivew, system design), write prompts for them and use as subagents
        - use Plan mode for complex task
        - try different models for different task
        - try to break task on as much atomic sub task as posible and move iterative
        - give as much useful context as posible to agent
        - actively contibute in AGENTS.md to strict the agent with proper behaivour in this project

[x] BeamTrainer
    [x] run and save score on eval on base setup
    [x] create abstraction for Candidate Pool (put candidate, get candidates)
    [x] iterate over epochs
    [x] train loop
    [x] for each candidate run train loop and save new candidate to Cnadidate Pool
    [x] as the result trainer should log the folder where the result saved, results: csv file with train/val values, best prompt, png with train curves

[ ] run the full trainer on the dummy initial system inputs
[ ] run again the full trainer but with gready approach
[ ] run again but start from good quality person written system inputs

[ ] clean the project
[ ] Update README.md



отримав вхідного кандидата
перевірив його перфоманс на валі щоб потім було як пруфати покращення завдяки процесу
починаю цикл по епохам
в епосі:
    витягую топ 2 кандидати (на початку 1)
    хочу зберігати лоси від трейнінгу
    для кожного кандидата:
        треную для нього двох дітей
        з кожної дитини зберігаю новий інпут та трейн лос
        зберігаю нового кандидата
    в кінці від кожного кандидата маю по 2 дитини, тобто це 4 нових промти із двох найкращих родин
    визначаю який із цих 4 кандидатів нових у епосі найкращий
    проганяю його на евалі, щоб мати динаміку
    збергіаю чекпоінт навчання
в результаті кількох епох я маю найкращого кандидата по трейну та по валу
також маю показникити навчання (навчання незалежне від валу)
також я розвивав в кожній епосі найкращі родини і робив по кілька дітей від родин


замішую транувальний датасет
ітеруюся по батчамм у датасеті
проганаю агента у паралелі на батчі із поточними інструкціями
накопичую знайдені проблеми
на основі інструкцій і накопичених пробелем генерую 3 варіанти покращень
валідую на цьому ж батчі ці покращення та залишаю кращого кандидата
продовжую навчання на наступному батчі із кращим кандидатом та зберігаю лос
в кінці повертаю найкращого кандидата та середній лос