#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>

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

    cv::Mat hsv, mask;
    cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(22, 40, 60), cv::Scalar(38, 255, 255), mask);
    cv::imwrite("output/mask_img1.png", mask);

    // 形态学：开运算去小噪点，闭运算补小洞
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::Mat maskMorph;
    cv::morphologyEx(mask, maskMorph, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(maskMorph, mask, cv::MORPH_CLOSE, kernel);
    cv::imwrite("output/mask_morph_img1.png", mask);

    // 找外轮廓
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::cout << "轮廓总数: " << contours.size() << "\n";

    cv::Mat result = src.clone();
    int count = 0;

    for (const auto& c : contours) {
        double area = cv::contourArea(c);
        cv::Rect box = cv::boundingRect(c);

        std::cout << "面积=" << area
                  << " bbox=(" << box.x << "," << box.y << ","
                  << box.width << "," << box.height << ")\n";

        if (area < 1000) continue;   // 暂时过滤小噪点，后面再定统一标准

        ++count;
        cv::rectangle(result, box, cv::Scalar(0, 0, 255), 3);
        cv::putText(result, std::to_string(count),
                    cv::Point(box.x, std::max(box.y - 10, 20)),
                    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 255), 2);
    }

    std::cout << "候选数量: " << count << "\n";
    cv::imwrite("output/result_img1.png", result);

    return 0;
}
