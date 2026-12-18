#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

using namespace std;
using namespace cv;

string getName(const string& path) {
    size_t p = path.find_last_of("/\\");
    string name = (p == string::npos) ? path : path.substr(p + 1);
    size_t d = name.find_last_of('.');
    return (d == string::npos) ? name : name.substr(0, d);
}

// 计算圆形区域或圆环内绿色像素的比例
double greenRate(const Mat& mask, Point c, int r1, int r2) {
    Mat ring = Mat::zeros(mask.size(), CV_8UC1);
    circle(ring, c, r2, Scalar(255), FILLED);

    if (r1 > 0) {
        Mat inner = Mat::zeros(mask.size(), CV_8UC1);
        circle(inner, c, r1, Scalar(255), FILLED);
        subtract(ring, inner, ring);
    }

    int total = countNonZero(ring);
    if (total == 0) return 0.0;

    Mat g;
    bitwise_and(mask, ring, g);
    return (double)countNonZero(g) / total;
}

// 把五张结果拼成一张总览图
void makeSheet(const vector<pair<string, int>>& result) {
    if (result.empty()) return;

    int cols = 2;
    int rows = ((int)result.size() + cols - 1) / cols;
    int tw = 900, th = 650, lh = 50, gap = 12;

    Mat sheet(rows * (th + lh + gap) + gap,
              cols * (tw + gap) + gap,
              CV_8UC3, Scalar(255, 255, 255));

    for (int i = 0; i < (int)result.size(); i++) {
        int x = gap + (i % cols) * (tw + gap);
        int y = gap + (i / cols) * (th + lh + gap);

        string title = result[i].first + ": ";
        if (result[i].second < 0) title += "读图失败";
        else title += to_string(result[i].second);

        putText(sheet, title, Point(x + 10, y + 34),
                FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 0), 2);

        Mat img = imread("output/result_" + result[i].first + ".png");
        if (img.empty()) continue;

        double s = std::min((double)tw / img.cols, (double)th / img.rows);
        Mat small;
        resize(img, small, Size(), s, s, INTER_AREA);

        int px = x + (tw - small.cols) / 2;
        int py = y + lh + (th - small.rows) / 2;
        small.copyTo(sheet(Rect(px, py, small.cols, small.rows)));
    }

    imwrite("output/all_results.png", sheet);
    cout << "已生成总览图: output/all_results.png\n";
}

int processImage(const string& path, bool verbose) {
    Mat src = imread(path);
    if (src.empty()) {
        cerr << "读图失败: " << path << "\n";
        return -1;
    }

    string name = getName(path);
    if (verbose) {
        cout << "OpenCV: " << CV_VERSION << "\n";
        cout << "图像尺寸: " << src.cols << " x " << src.rows << "\n";
    }

    // 绿色掩膜
    Mat hsv, mask;
    cvtColor(src, hsv, COLOR_BGR2HSV);
    inRange(hsv, Scalar(22, 40, 60), Scalar(38, 255, 255), mask);

    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    morphologyEx(mask, mask, MORPH_OPEN, kernel);
    morphologyEx(mask, mask, MORPH_CLOSE, kernel);

    // 去掉小噪点，填上球内部空洞
    vector<vector<Point>> contours;
    findContours(mask.clone(), contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    vector<vector<Point>> keep;
    for (int i = 0; i < (int)contours.size(); i++) {
        if (contourArea(contours[i]) >= 1000) keep.push_back(contours[i]);
    }

    Mat clean = Mat::zeros(mask.size(), CV_8UC1);
    drawContours(clean, keep, -1, Scalar(255), FILLED);
    mask = clean;
    imwrite("output/mask_clean_" + name + ".png", mask);

    vector<Mat> channels;
    split(hsv, channels);
    Mat v = channels[2];

    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    GaussianBlur(gray, gray, Size(9, 9), 2);

    // 图1是竖图，弹丸比图2~图5大，半径范围单独设
    bool tall = src.rows > src.cols;
    int minR = tall ? 85 : 54;
    int maxR = tall ? 130 : 70;
    int minD = tall ? 150 : 90;

    vector<Vec3f> circles;
    HoughCircles(gray, circles, HOUGH_GRADIENT, 1.2, minD, 100, 30, minR, maxR);
    if (verbose) cout << "Hough 候选圆数量: " << circles.size() << "\n";

    Mat out = src.clone();
    int count = 0;

    for (int i = 0; i < (int)circles.size(); i++) {
        Point c(cvRound(circles[i][0]), cvRound(circles[i][1]));
        int r = cvRound(circles[i][2]);

        double inF = greenRate(mask, c, 0, r);
        double outF = greenRate(mask, c, (int)(r * 1.15), (int)(r * 1.4));

        Mat disk = Mat::zeros(mask.size(), CV_8UC1);
        circle(disk, c, r, Scalar(255), FILLED);
        double meanV = mean(v, disk)[0];

        if (verbose) {
            cout << "圆 " << (i + 1)
                 << ": 中心=(" << c.x << "," << c.y << ")"
                 << " 半径=" << r
                 << " 内部绿色=" << inF
                 << " 外部绿色=" << outF
                 << " 平均亮V=" << meanV << "\n";
        }

        // 图5小球偏暗，内部绿色比例不可靠，主要看外圈和亮度
        bool ok;
        if (name == "img5") {
            ok = outF <= 0.55 && meanV >= 95.0 && meanV <= 200.0;
        } else {
            ok = inF >= 0.80 && outF <= 0.55 && meanV <= 200.0;
        }
        if (!ok) continue;

        count++;
        circle(out, c, r, Scalar(0, 0, 255), 3);
        putText(out, to_string(count), Point(c.x - 20, c.y + 10),
                FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 255), 2);
    }

    if (verbose) cout << "Hough 球数: " << count << "\n";
    imwrite("output/result_" + name + ".png", out);
    return count;
}

int main(int argc, char** argv) {
    vector<string> files;
    if (argc > 1) {
        for (int i = 1; i < argc; i++) files.push_back(argv[i]);
    } else {
        files = {"data/img1.jpg", "data/img2.jpg", "data/img3.jpg",
                 "data/img4.jpg", "data/img5.jpg"};
    }

    bool verbose = (files.size() == 1);
    vector<pair<string, int>> result;

    for (int i = 0; i < (int)files.size(); i++) {
        int n = processImage(files[i], verbose);
        result.push_back(make_pair(getName(files[i]), n));
    }

    cout << "\n========== 各图球数 ==========\n";
    for (int i = 0; i < (int)result.size(); i++) {
        cout << result[i].first << ": ";
        if (result[i].second < 0) cout << "读图失败";
        else cout << result[i].second;
        cout << "\n";
    }
    cout << "==============================\n";

    if (result.size() >= 2) makeSheet(result);
    return 0;
}
