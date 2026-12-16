#include <opencv2/opencv.hpp>
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "用法: " << argv[0] << " <图片路径>\n";
        return 1;
    }

    cv::Mat src = cv::imread(argv[1]);
    if (src.empty()) {
        std::cerr << "读图失败: " << argv[1] << "\n";
        return 1;
    }

    std::cout << "OpenCV: " << CV_VERSION << "\n";
    std::cout << "图像尺寸: " << src.cols << " x " << src.rows << "\n";

    // 1. HSV 绿色区域
    cv::Mat hsv, mask;
    cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(22, 40, 60), cv::Scalar(38, 255, 255), mask);

    // 2. 形态学：去小噪点、补小洞
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::Mat maskMorph;
    cv::morphologyEx(mask, maskMorph, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(maskMorph, mask, cv::MORPH_CLOSE, kernel);
    cv::imwrite("output/mask_morph_img1.png", mask);

    // 2.5 填补 mask 内部的洞（高光可能形成洞），同时去掉微小噪点
    std::vector<std::vector<cv::Point>> cleanContours;
    cv::findContours(mask.clone(), cleanContours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<std::vector<cv::Point>> goodContours;
    for (const auto& c : cleanContours) {
        if (cv::contourArea(c) < 1000) continue;
        goodContours.push_back(c);
    }

    cv::Mat cleanMask = cv::Mat::zeros(mask.size(), CV_8UC1);
    cv::drawContours(cleanMask, goodContours, -1, cv::Scalar(255), cv::FILLED);
    mask = cleanMask;
    cv::imwrite("output/mask_clean_img1.png", mask);

    // 3. 距离变换：球心处值最大
    cv::Mat dist;
    cv::distanceTransform(mask, dist, cv::DIST_L2, 5);

    double minDist = 0.0, maxDist = 0.0;
    cv::minMaxLoc(dist, &minDist, &maxDist);
    std::cout << "距离变换最大值: " << maxDist << "\n";

    // 4. 取距离峰作为种子
    const double seedRatio = 0.5;
    cv::Mat seedMask;
    cv::threshold(dist, seedMask, seedRatio * maxDist, 255, cv::THRESH_BINARY);
    seedMask.convertTo(seedMask, CV_8U);
    cv::imwrite("output/seeds_img1.png", seedMask);

    cv::Mat labels;
    int labelCount = cv::connectedComponents(seedMask, labels);
    std::cout << "种子数量: " << (labelCount - 1) << "\n";

    // 5. 构造 watershed 的 markers
    // 0 = 未知；1 = 背景；2 及以后 = 每个球的种子
    cv::Mat markers = labels + 1;

    cv::Mat nonSeedMask = (labels == 0);
    cv::Mat insideMask = (mask > 0);
    cv::Mat unknownMask;
    cv::bitwise_and(nonSeedMask, insideMask, unknownMask);
    markers.setTo(0, unknownMask);

    // 6. 分水岭分割
    cv::watershed(src, markers);

    // 7. 一个标签区域 = 一个球
    cv::Mat result = src.clone();
    int count = 0;

    for (int label = 2; label <= labelCount; ++label) {
        cv::Mat region = (markers == label);
        int area = cv::countNonZero(region);
        if (area == 0) continue;

        cv::Rect box = cv::boundingRect(region);

        std::cout << "区域 " << (label - 1)
                  << ": 面积=" << area
                  << " bbox=(" << box.x << "," << box.y << ","
                  << box.width << "," << box.height << ")\n";

        ++count;
        cv::rectangle(result, box, cv::Scalar(0, 0, 255), 3);
        cv::putText(result, std::to_string(count),
                    cv::Point(box.x, std::max(box.y - 10, 20)),
                    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 255), 2);
    }

    std::cout << "分水岭球数: " << count << "\n";
    cv::imwrite("output/result_img1.png", result);

    return 0;
}
