#include <opencv2/opencv.hpp>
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

    std::string path = argv[1];
    size_t slash = path.find_last_of("/\\");
    std::string fileName = (slash == std::string::npos)
                               ? path
                               : path.substr(slash + 1);
    size_t dot = fileName.find_last_of('.');
    std::string baseName = (dot == std::string::npos)
                               ? fileName
                               : fileName.substr(0, dot);

    std::cout << "OpenCV: " << CV_VERSION << "\n";
    std::cout << "图像尺寸: " << src.cols << " x " << src.rows << "\n";

    // 1. 绿色 mask
    cv::Mat hsv, mask;
    cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(22, 40, 60), cv::Scalar(38, 255, 255), mask);

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::Mat maskMorph;
    cv::morphologyEx(mask, maskMorph, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(maskMorph, mask, cv::MORPH_CLOSE, kernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<std::vector<cv::Point>> goodContours;
    for (const auto& c : contours) {
        if (cv::contourArea(c) < 1000) continue;
        goodContours.push_back(c);
    }

    cv::Mat cleanMask = cv::Mat::zeros(mask.size(), CV_8UC1);
    cv::drawContours(cleanMask, goodContours, -1, cv::Scalar(255), cv::FILLED);
    mask = cleanMask;
    cv::imwrite("output/mask_clean_" + baseName + ".png", mask);

    std::vector<cv::Mat> hsvChannels;
    cv::split(hsv, hsvChannels);
    cv::Mat vChannel = hsvChannels[2];

    // 2. 灰度图 + 模糊
    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, cv::Size(9, 9), 2);

    // 3. Hough 候选圆
    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(gray, circles, cv::HOUGH_GRADIENT,
                     1.2, 90, 100, 30, 40, 85);

    std::cout << "Hough 候选圆数量: " << circles.size() << "\n";

    cv::Mat result = src.clone();
    int count = 0;

    for (size_t i = 0; i < circles.size(); ++i) {
        cv::Point center(cvRound(circles[i][0]), cvRound(circles[i][1]));
        int radius = cvRound(circles[i][2]);

        // 圆内部：绿色比例
        cv::Mat innerMask = cv::Mat::zeros(mask.size(), CV_8UC1);
        cv::circle(innerMask, center, radius, cv::Scalar(255), cv::FILLED);

        int innerTotal = cv::countNonZero(innerMask);
        cv::Mat innerGreenMask;
        cv::bitwise_and(mask, innerMask, innerGreenMask);
        int innerGreen = cv::countNonZero(innerGreenMask);
        double innerFrac = (innerTotal > 0)
                               ? (double)innerGreen / (double)innerTotal
                               : 0.0;

        // 圆外一圈：1.15R 到 1.4R 的环带里，绿色比例
        int rInner = (int)(radius * 1.15);
        int rOuter = (int)(radius * 1.4);

        cv::Mat outerMask = cv::Mat::zeros(mask.size(), CV_8UC1);
        cv::circle(outerMask, center, rOuter, cv::Scalar(255), cv::FILLED);

        cv::Mat innerBoundMask = cv::Mat::zeros(mask.size(), CV_8UC1);
        cv::circle(innerBoundMask, center, rInner, cv::Scalar(255), cv::FILLED);

        cv::Mat annulus;
        cv::subtract(outerMask, innerBoundMask, annulus);

        int outerTotal = cv::countNonZero(annulus);
        cv::Mat outerGreenMask;
        cv::bitwise_and(mask, annulus, outerGreenMask);
        int outerGreen = cv::countNonZero(outerGreenMask);
        double outerFrac = (outerTotal > 0)
                               ? (double)outerGreen / (double)outerTotal
                               : 0.0;

        // 圆内平均亮度
        double meanV = cv::mean(vChannel, innerMask)[0];

        std::cout << "圆 " << (i + 1)
                  << ": 中心=(" << center.x << "," << center.y << ")"
                  << " 半径=" << radius
                  << " 内部绿色=" << innerFrac
                  << " 外部绿色=" << outerFrac
                  << " 平均亮V=" << meanV << "\n";

        // 过滤假圆
        if (innerFrac < 0.80) continue;
        if (outerFrac > 0.31) continue;
        if (meanV > 200.0) continue;

        ++count;
        cv::circle(result, center, radius, cv::Scalar(0, 0, 255), 3);
        cv::putText(result, std::to_string(count),
                    cv::Point(center.x - 20, center.y + 10),
                    cv::FONT_HERSHEY_SIMPLEX, 1.0,
                    cv::Scalar(0, 255, 255), 2);
    }

    std::cout << "Hough 球数: " << count << "\n";
    cv::imwrite("output/result_" + baseName + ".png", result);
    return 0;
}
