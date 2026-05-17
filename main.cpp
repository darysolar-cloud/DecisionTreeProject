#include <QApplication>
#include <QMainWindow>
#include <QGraphicsView>
#include <QGraphicsScene>
#include <QGraphicsEllipseItem>
#include <QGraphicsTextItem>
#include <QGraphicsLineItem>
#include <QPainterPath>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QPushButton>
#include <QRadioButton>
#include <QButtonGroup>
#include <QCheckBox>
#include <QLineEdit>
#include <QLabel>
#include <QWidget>
#include <QString>
#include <QPen>
#include <QBrush>
#include <QFont>
#include <QColor>
#include <QFileDialog>
#include <QPainter>
#include <QMessageBox>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <map>
#include <algorithm>

using namespace std;

// Критерий разделения характеристик в узлах дерева
enum SplitCriterion {
    GINI,
    ENTROPY
};

// Структура, содержащая обучающие признаки и оценку студента
struct Student {
    int attendance;
    int labs;
    int testScore;
    bool courseProject;
    int finalGrade;
};

// Узел дерева решений
class Node {
public:
    string question;
    string result;
    string feature;
    int threshold;
    bool isLeaf;
    int height;
    Node* left;
    Node* right;

    Node() {
        question = "";
        result = "";
        feature = "";
        threshold = 0;
        isLeaf = false;
        height = 1;
        left = nullptr;
        right = nullptr;
    }

    ~Node() {
        if (left) delete left;
        if (right) delete right;
    }
};

// Реализация классического дерева решений CART с возможностью AVL-балансировки
class DecisionTree {
private:
    Node* root;
    int maxDepth;
    int minSamples;
    bool useAVLBalance;
    SplitCriterion criterion;

    // Расчет индекса Джини для оценки неоднородности подвыборки
    double ginis(vector<Student>& data) {
        if (data.empty()) return 0.0;
        map<int, int> counts;
        for (auto& s : data) counts[s.finalGrade]++;
        double impurity = 1.0;
        for (auto& pair : counts) {
            double p = (double)pair.second / data.size();
            impurity -= p * p;
        }
        return impurity;
    }

    // Расчет информационной энтропии Шеннона
    double entropy(vector<Student>& data) {
        if (data.empty()) return 0.0;
        map<int, int> counts;
        for (auto& s : data) counts[s.finalGrade]++;
        double ent = 0.0;
        for (auto& pair : counts) {
            double p = (double)pair.second / data.size();
            if (p > 0) {
                ent -= p * log2(p);
            }
        }
        return ent;
    }

    // Проверка, принадлежат ли все объекты выборки к одному классу
    bool pure(vector<Student>& data) {
        if (data.empty()) return true;
        int grade = data[0].finalGrade;
        for (auto& s : data) {
            if (s.finalGrade != grade) return false;
        }
        return true;
    }

    // Определение мажоритарного класса в подвыборке
    int majorityClass(vector<Student>& data) {
        map<int, int> counts;
        for (auto& s : data) counts[s.finalGrade]++;
        int bestClass = -1;
        int bestCount = -1;
        for (auto& pair : counts) {
            if (pair.second > bestCount) {
                bestCount = pair.second;
                bestClass = pair.first;
            }
        }
        return bestClass;
    }

    // Извлечение числового значения признака по его строковому имени
    int getFeature(Student& s, const string& feature) {
        if (feature == "attendance") return s.attendance;
        if (feature == "labs") return s.labs;
        if (feature == "testScore") return s.testScore;
        if (feature == "courseProject") return s.courseProject ? 1 : 0;
        return 0;
    }

    // Разделение исходного набора данных на два подмножества по порогу признака
    void splitData(vector<Student>& data, const string& feature, int threshold,
                   vector<Student>& left, vector<Student>& right) {
        for (auto& s : data) {
            if (getFeature(s, feature) <= threshold) left.push_back(s);
            else right.push_back(s);
        }
    }

    // Эвристическая оценка высоты поддерева для механизма балансировки
    int estimateHeight(vector<Student>& data, int currentDepth) {
        if (data.empty() || pure(data) || currentDepth >= maxDepth || (int)data.size() <= minSamples) {
            return 1;
        }
        return 1 + static_cast<int>(log2(data.size()));
    }

    // Поиск оптимального признака и порога для разбиения с учетом баланса высот
    pair<string, int> bestSplit(vector<Student>& data, int currentDepth) {
        vector<string> features = {"attendance", "labs", "testScore", "courseProject"};
        double bestScore = 999999.0;
        string bestFeature = "";
        int bestThreshold = 0;

        for (const string& feature : features) {
            int startThresh = 0;
            int endThresh = (feature == "courseProject") ? 0 : 100;
            int step = (feature == "courseProject") ? 1 : 5;

            for (int threshold = startThresh; threshold <= endThresh; threshold += step) {
                vector<Student> left, right;
                splitData(data, feature, threshold, left, right);
                if (left.empty() || right.empty()) continue;

                double leftImpurity = (criterion == GINI) ? ginis(left) : entropy(left);
                double rightImpurity = (criterion == GINI) ? ginis(right) : entropy(right);
                double score = ((double)left.size() / data.size()) * leftImpurity +
                               ((double)right.size() / data.size()) * rightImpurity;

                // Добавление штрафа за дисбаланс высот ветвей при использовании AVL-подхода
                if (useAVLBalance) {
                    int hLeft = estimateHeight(left, currentDepth + 1);
                    int hRight = estimateHeight(right, currentDepth + 1);
                    int balanceFactor = abs(hLeft - hRight);
                    if (balanceFactor > 1) {
                        score += balanceFactor * 0.25;
                    }
                }

                if (score < bestScore) {
                    bestScore = score;
                    bestFeature = feature;
                    bestThreshold = threshold;
                }
            }
        }
        return {bestFeature, bestThreshold};
    }

    // Рекурсивное построение структуры дерева решений
    Node* build(vector<Student>& data, int depth) {
        Node* node = new Node();
        if (data.empty()) {
            node->isLeaf = true;
            node->result = "Нет данных";
            return node;
        }
        if (pure(data)) {
            node->isLeaf = true;
            node->result = "Оценка " + to_string(data[0].finalGrade);
            return node;
        }
        if (depth >= maxDepth || (int)data.size() <= minSamples) {
            node->isLeaf = true;
            node->result = "Оценка " + to_string(majorityClass(data));
            return node;
        }

        auto split = bestSplit(data, depth);
        string feature = split.first;
        int threshold = split.second;

        if (feature == "") {
            node->isLeaf = true;
            node->result = "Оценка " + to_string(majorityClass(data));
            return node;
        }

        node->feature = feature;
        node->threshold = threshold;

        if (feature == "courseProject") {
            node->question = "Курсовой проект сдан?";
        } else if (feature == "attendance") {
            node->question = "Посещаемость > " + to_string(threshold) + "%?";
        } else if (feature == "labs") {
            node->question = "Выполнено работ > " + to_string(threshold) + "%?";
        } else if (feature == "testScore") {
            node->question = "Балл за тест > " + to_string(threshold) + "?";
        }

        vector<Student> left, right;
        splitData(data, feature, threshold, left, right);
        node->left = build(left, depth + 1);
        node->right = build(right, depth + 1);

        int hL = node->left ? node->left->height : 0;
        int hR = node->right ? node->right->height : 0;
        node->height = 1 + max(hL, hR);
        return node;
    }

    // Подсчет общего количества узлов в дереве
    int countNodes(Node* node) {
        if (!node) return 0;
        return 1 + countNodes(node->left) + countNodes(node->right);
    }

    // Рекурсивное предсказание класса для переданного объекта
    string predictNode(Node* node, Student& s) {
        if (!node) return "Нет данных";
        if (node->isLeaf) return node->result;
        int val = getFeature(s, node->feature);
        if (val <= node->threshold) {
            return predictNode(node->left, s);
        } else {
            return predictNode(node->right, s);
        }
    }

public:
    DecisionTree(int depth, int samples, bool avlBalance, SplitCriterion crit = GINI) {
        root = nullptr;
        maxDepth = depth;
        minSamples = samples;
        useAVLBalance = avlBalance;
        criterion = crit;
    }

    ~DecisionTree() {
        if (root) delete root;
    }

    void train(vector<Student>& data) {
        if (root) delete root;
        root = build(data, 0);
    }

    string predict(Student& s) {
        return predictNode(root, s);
    }

    Node* getRoot() { return root; }
    int getHeight() { return root ? root->height : 0; }
    int getNodeCount() { return countNodes(root); }
};

// Главное окно графического интерфейса пользователя
class MainWindow : public QMainWindow {
private:
    QGraphicsScene* scene;
    QGraphicsView* view;
    QLabel* infoLabel;
    QLabel* predictResultLabel;
    DecisionTree* tree;
    map<Node*, int> nodeXPositions;
    QRadioButton* giniRadio;
    QRadioButton* entropyRadio;
    QLineEdit* attendanceInput;
    QLineEdit* labsInput;
    QLineEdit* testScoreInput;
    QCheckBox* projectCheck;

    enum TreeMode { UNBALANCED, AVL_BALANCED, PRUNED };
    TreeMode currentMode;

    // Формирование синтетического набора данных для обучения
    vector<Student> createDataset() {
        return {
            {95, 90, 92, true, 5}, {88, 85, 87, true, 5}, {80, 70, 75, true, 4},
            {72, 68, 70, true, 4}, {65, 60, 55, true, 3}, {60, 58, 52, true, 3},
            {40, 30, 25, false, 2}, {35, 20, 15, false, 2}, {90, 95, 98, true, 5},
            {55, 50, 48, true, 3}, {50, 90, 95, true, 5}, {95, 40, 20, true, 3},
            {75, 80, 85, false, 2}, {70, 95, 60, true, 4}, {50, 45, 40, true, 3},
            {20, 25, 30, false, 2}, {85, 88, 90, true, 5}, {77, 65, 72, true, 4},
            {66, 62, 58, true, 3}, {58, 91, 89, true, 5}, {92, 55, 50, true, 4},
            {30, 80, 82, false, 2}, {82, 84, 86, true, 5}, {74, 71, 69, true, 4},
            {68, 59, 55, true, 3}, {25, 20, 18, false, 2}, {97, 99, 100, true, 5},
            {10, 15, 12, false, 2}, {45, 85, 90, true, 4}, {78, 45, 30, true, 3},
            {83, 76, 80, true, 4}, {59, 61, 63, true, 3}, {22, 18, 20, false, 2},
            {91, 92, 95, true, 5}
        };
    }

    SplitCriterion getSelectedCriterion() {
        return giniRadio->isChecked() ? GINI : ENTROPY;
    }

    // Вычисление горизонтальных координат узлов для ровного графического вывода
    int calculatePositions(Node* node, int& leafCounter, int spacing) {
        if (!node) return 0;
        if (node->isLeaf) {
            int x = leafCounter * spacing + 100;
            nodeXPositions[node] = x;
            leafCounter++;
            return x;
        }
        int leftX = calculatePositions(node->left, leafCounter, spacing);
        int rightX = calculatePositions(node->right, leafCounter, spacing);
        int centerX = (leftX + rightX) / 2;
        nodeXPositions[node] = centerX;
        return centerX;
    }

    // Рекурсивная отрисовка элементов дерева на QGraphicsScene
    void drawTree(Node* node, int y, int level = 0) {
        if (!node || nodeXPositions.find(node) == nodeXPositions.end()) return;

        QString text = node->isLeaf ? QString::fromStdString(node->result) :
                           QString::fromStdString(node->question);
        QGraphicsTextItem* txt = new QGraphicsTextItem(text);
        int fontSize = qMax(8, 11 - level / 2);
        QFont font("Segoe UI", fontSize, QFont::Bold);
        txt->setFont(font);
        txt->setDefaultTextColor(QColor(44, 62, 80));

        int textWidth = txt->boundingRect().width();
        int nodeWidth = textWidth + 24;
        int nodeHeight = 40;
        int currentX = nodeXPositions[node];
        int nodeX = currentX - nodeWidth / 2;

        txt->setPos(nodeX + (nodeWidth - textWidth) / 2, y + (nodeHeight - txt->boundingRect().height()) / 2);

        QColor nodeBg = node->isLeaf ? QColor(233, 247, 239) : QColor(235, 242, 250);
        QColor nodeBorder = node->isLeaf ? QColor(46, 204, 113) : QColor(52, 152, 219);

        QPen pen(nodeBorder, 2);
        QBrush brush(nodeBg);
        QPainterPath path;
        path.addRoundedRect(nodeX, y, nodeWidth, nodeHeight, 12, 12);
        scene->addPath(path, pen, brush);
        scene->addItem(txt);

        int currentCenterX = currentX;
        int currentCenterY = y + nodeHeight;
        QPen linePen(QColor(189, 195, 199), 2);
        QFont labelFont("Segoe UI", 8, QFont::Normal);
        int childY = y + 130;

        if (node->left) {
            int targetX = nodeXPositions[node->left];
            scene->addLine(currentCenterX, currentCenterY, targetX, childY, linePen);
            QString edgeLabel = "Нет";
            QGraphicsTextItem* label = scene->addText(edgeLabel, labelFont);
            label->setDefaultTextColor(QColor(127, 140, 141));
            label->setPos((currentCenterX + targetX) / 2 - 25, (currentCenterY + childY) / 2 - 10);
            scene->addEllipse(targetX - 3, childY - 3, 6, 6, QPen(Qt::NoPen), QBrush(QColor(189, 195, 199)));
            drawTree(node->left, childY, level + 1);
        }

        if (node->right) {
            int targetX = nodeXPositions[node->right];
            scene->addLine(currentCenterX, currentCenterY, targetX, childY, linePen);
            QString edgeLabel = "Да";
            QGraphicsTextItem* label = scene->addText(edgeLabel, labelFont);
            label->setDefaultTextColor(QColor(127, 140, 141));
            label->setPos((currentCenterX + targetX) / 2 + 10, (currentCenterY + childY) / 2 - 10);
            scene->addEllipse(targetX - 3, childY - 3, 6, 6, QPen(Qt::NoPen), QBrush(QColor(189, 195, 199)));
            drawTree(node->right, childY, level + 1);
        }
    }

    // Перерисовка графической сцены
    void renderTreeToScene() {
        scene->clear();
        nodeXPositions.clear();
        int leafCounter = 0;
        int leafSpacing = 160;
        calculatePositions(tree->getRoot(), leafCounter, leafSpacing);
        int totalWidth = leafCounter * leafSpacing + 200;
        scene->setSceneRect(0, 0, qMax(1500, totalWidth), 1200);
        drawTree(tree->getRoot(), 40);
    }

    // Обновление текстовой информации о параметрах построенного дерева
    void updateInfo(DecisionTree* currentTree, QString type, QString optimization) {
        QString critStr = (getSelectedCriterion() == GINI) ? "Индекс Джини" : "Энтропия Шеннона";
        QString info = "<b>Тип конфигурации:</b><br>" + type +
                       "<br><br><b>Метрика оптимизации:</b><br>" + optimization +
                       "<br><br><b>Критерий разветвления:</b><br>" + critStr +
                       "<br><br><b>Текущая высота дерева:</b><br>" + QString::number(currentTree->getHeight()) +
                       "<br><br><b>Общее число узлов:</b><br>" + QString::number(currentTree->getNodeCount());
        infoLabel->setText(info);
    }

    // Построение несбалансированного дерева (стандартный алгоритм CART)
    void buildUnbalancedTree() {
        currentMode = UNBALANCED;
        vector<Student> data = createDataset();
        if (tree) delete tree;
        tree = new DecisionTree(20, 1, false, getSelectedCriterion());
        tree->train(data);
        renderTreeToScene();
        updateInfo(tree, "Несбалансированное дерево решений", "Отсутствует (Чистый алгоритм CART)");
    }

    // Построение сбалансированного дерева по AVL эвристике
    void buildAVLBalancedTree() {
        currentMode = AVL_BALANCED;
        vector<Student> data = createDataset();
        if (tree) delete tree;
        tree = new DecisionTree(20, 1, true, getSelectedCriterion());
        tree->train(data);
        renderTreeToScene();
        updateInfo(tree, "Сбалансированная структура (AVL)", "Адаптированный AVL-подход контроля высот");
    }

    // Построение оптимизированного дерева методами пре-прунинга
    void buildPrunedTree() {
        currentMode = PRUNED;
        vector<Student> data = createDataset();
        if (tree) delete tree;
        tree = new DecisionTree(4, 5, false, getSelectedCriterion());
        tree->train(data);
        renderTreeToScene();
        updateInfo(tree, "Оптимизация дерева (Прунинг)", "Pre-pruning (Ограничение глубины/выборки)");
    }

    // Слот-обработчик изменения используемой метрики
    void onCriterionChanged() {
        if (currentMode == UNBALANCED) buildUnbalancedTree();
        else if (currentMode == AVL_BALANCED) buildAVLBalancedTree();
        else if (currentMode == PRUNED) buildPrunedTree();
    }

    // Обработка ручного тестирования введенных признаков студента
    void executeManualSearch() {
        if (!tree) return;
        int att = attendanceInput->text().toInt();
        int lb = labsInput->text().toInt();
        int tst = testScoreInput->text().toInt();
        bool proj = projectCheck->isChecked();

        Student customStudent = { att, lb, tst, proj, 0 };
        string result = tree->predict(customStudent);
        predictResultLabel->setText("Результат поиска: <b>" + QString::fromStdString(result) + "</b>");
    }

    // Экспорт отображаемой структуры графа в графический файл PNG
    void exportTreeToImage() {
        if (!scene || !tree) return;
        QString filePath = QFileDialog::getSaveFileName(this,
                                                        "Сохранить структуру дерева решений",
                                                        "DecisionTree.png",
                                                        "Изображения PNG (*.png);;Все файлы (*.*)");

        if (filePath.isEmpty()) return;

        QRectF sceneRect = scene->itemsBoundingRect();
        sceneRect.adjust(-40, -40, 40, 40);

        QImage image(sceneRect.size().toSize(), QImage::Format_ARGB32_Premultiplied);
        image.fill(Qt::white);

        QPainter painter(&image);
        painter.setRenderHint(QPainter::Antialiasing);
        scene->render(&painter, QRectF(), sceneRect);
        painter.end();

        if (image.save(filePath, "PNG")) {
            QMessageBox::information(this, "Успех", "Structure дерева успешно сохранена как изображение!");
        } else {
            QMessageBox::critical(this, "Ошибка", "Не удалось записать файл изображения.");
        }
    }

public:
    MainWindow(QWidget* parent = nullptr) : QMainWindow(parent) {
        resize(1550, 950);
        setWindowTitle("Оптимизация и балансировка дерева принятия решений");
        tree = nullptr;
        currentMode = UNBALANCED;

        QWidget* central = new QWidget();
        setCentralWidget(central);
        QHBoxLayout* mainLayout = new QHBoxLayout();
        central->setLayout(mainLayout);
        QVBoxLayout* controls = new QVBoxLayout();

        QLabel* critLabel = new QLabel("<b>Выбор критерия разбиения:</b>");
        giniRadio = new QRadioButton("Индекс Джини (CART)");
        entropyRadio = new QRadioButton("Энтропия (Шеннон)");
        giniRadio->setChecked(true);

        QButtonGroup* critGroup = new QButtonGroup(this);
        critGroup->addButton(giniRadio);
        critGroup->addButton(entropyRadio);

        controls->addWidget(critLabel);
        controls->addWidget(giniRadio);
        controls->addWidget(entropyRadio);
        controls->addSpacing(10);

        QPushButton* normalBtn = new QPushButton("Несбалансированное дерево");
        QPushButton* optimizedBtn = new QPushButton("Балансировка (AVL)");
        QPushButton* pruningBtn = new QPushButton("Оптимизация (Прунинг)");

        QString btnStyle =
            "QPushButton {"
            "font-family: 'Segoe UI'; font-size: 13px; font-weight: bold;"
            "background-color: #34495e; color: white;"
            "border: none; border-radius: 6px; padding: 10px 15px; min-height: 25px;"
            "}"
            "QPushButton:hover { background-color: #415b76; }"
            "QPushButton:pressed { background-color: #2c3e50; }";

        normalBtn->setStyleSheet(btnStyle);
        optimizedBtn->setStyleSheet(btnStyle);
        pruningBtn->setStyleSheet(btnStyle);

        controls->addWidget(normalBtn);
        controls->addWidget(optimizedBtn);
        controls->addWidget(pruningBtn);

        QPushButton* exportBtn = new QPushButton("Сохранить как изображение");
        exportBtn->setStyleSheet(
            "QPushButton { font-family: 'Segoe UI'; font-weight: bold; background-color: #2980b9; color: white; "
            "border: none; border-radius: 6px; padding: 10px 15px; min-height: 25px; }"
            "QPushButton:hover { background-color: #3498db; }"
            );
        controls->addWidget(exportBtn);

        infoLabel = new QLabel();
        infoLabel->setMinimumWidth(280);
        infoLabel->setStyleSheet("QLabel { background-color: #f8f9fa; border: 1px solid #e9ecef; border-radius: 6px; padding: 12px; color: #2c3e50; }");
        controls->addWidget(infoLabel);
        controls->addSpacing(10);

        // Инициализация элементов ввода формы тестирования
        QLabel* searchTitle = new QLabel("<b>Какую оценку поставить студенту?:</b>");
        controls->addWidget(searchTitle);

        QLabel* attendanceLabel = new QLabel("Посещаемость лекций (0-100%):");
        controls->addWidget(attendanceLabel);
        attendanceInput = new QLineEdit();
        attendanceInput->setText("75");
        controls->addWidget(attendanceInput);

        QLabel* labsLabel = new QLabel("Выполненные лабораторные (0-100%):");
        controls->addWidget(labsLabel);
        labsInput = new QLineEdit();
        labsInput->setText("80");
        controls->addWidget(labsInput);

        QLabel* testLabel = new QLabel("Баллы за итоговый тест (0-100):");
        controls->addWidget(testLabel);
        testScoreInput = new QLineEdit();
        testScoreInput->setText("85");
        controls->addWidget(testScoreInput);

        projectCheck = new QCheckBox("Курсовой проект сдан");
        projectCheck->setChecked(true);
        controls->addWidget(projectCheck);

        QPushButton* searchBtn = new QPushButton("Выполнить поиск решения");
        searchBtn->setStyleSheet(
            "QPushButton { font-family: 'Segoe UI'; font-weight: bold; background-color: #27ae60; color: white; "
            "border: none; border-radius: 6px; padding: 10px; }"
            "QPushButton:hover { background-color: #2ecc71; }"
            );
        controls->addWidget(searchBtn);

        predictResultLabel = new QLabel("Результат поиска: <i>ожидание...</i>");
        predictResultLabel->setStyleSheet("QLabel { background-color: #e8f8f5; border: 1px solid #a3e4d7; border-radius: 6px; padding: 10px; color: #16a085; }");
        controls->addWidget(predictResultLabel);

        controls->addStretch();
        mainLayout->addLayout(controls);

        scene = new QGraphicsScene();
        scene->setBackgroundBrush(QBrush(Qt::white));
        view = new QGraphicsView(scene);
        view->setRenderHint(QPainter::Antialiasing);
        view->setStyleSheet("QGraphicsView { border: 1px solid #e9ecef; border-radius: 8px; background-color: white; }");
        view->setDragMode(QGraphicsView::ScrollHandDrag);
        mainLayout->addWidget(view);

        // Привязка сигналов интерфейса к обработчикам
        connect(normalBtn, &QPushButton::clicked, this, &MainWindow::buildUnbalancedTree);
        connect(optimizedBtn, &QPushButton::clicked, this, &MainWindow::buildAVLBalancedTree);
        connect(pruningBtn, &QPushButton::clicked, this, &MainWindow::buildPrunedTree);
        connect(giniRadio, &QRadioButton::toggled, this, &MainWindow::onCriterionChanged);
        connect(entropyRadio, &QRadioButton::toggled, this, &MainWindow::onCriterionChanged);

        connect(searchBtn, &QPushButton::clicked, this, [this]() {
            executeManualSearch();
        });
        connect(exportBtn, &QPushButton::clicked, this, [this]() {
            exportTreeToImage();
        });

        buildUnbalancedTree();
    }

    ~MainWindow() {
        if (tree) delete tree;
    }
};

int main(int argc, char *argv[]) {
    QApplication app(argc, argv);
    MainWindow window;
    window.show();
    return app.exec();
}
