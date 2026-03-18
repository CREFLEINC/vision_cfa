import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

class HeatMap:
    def __init__(self):
        self.color_degree = 255.
        self.vmin = 1.
        self.vmax = 255. * 0.4+ self.vmin * 0.6
        self.norm = colors.Normalize(vmin=self.vmin, vmax=self.vmax)
        self.alpha = 0.2
        self.isSave = False

    def draw(self, image, score_map, f_name, idx, threshold=0.5, draw_bbox=False):
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        resized_score_map = cv2.resize(score_map,
                                       dsize=(image.shape[1], image.shape[0]),
                                       interpolation=cv2.INTER_LINEAR)

        resized_score_map = resized_score_map * self.color_degree

        # 임계값을 넘는 영역만 남기기
        mask = (resized_score_map >= threshold * 255).astype(np.uint8)

        # 외곽선 찾기
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 원본 이미지에 히트맵 덧씌우기
        fig = plt.figure(frameon=False)
        x = image.shape[1] / fig.dpi
        y = image.shape[0] / fig.dpi
        fig.set_figwidth(x)
        fig.set_figheight(y)
        ax = plt.Axes(fig, [0., 0., 1., 1.])
        ax.set_axis_off()
        fig.add_axes(ax)

        plt.imshow(image, interpolation='none', aspect='auto')
        plt.imshow(resized_score_map, norm=self.norm, cmap='jet', interpolation='none', aspect='auto', alpha=self.alpha)
        fig.canvas.draw()
        composed_img = np.array(fig.canvas.renderer._renderer)
        composed_img = cv2.cvtColor(composed_img, cv2.COLOR_BGR2RGB)

        # 바운딩 박스 그리기
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(composed_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # 히트맵의 최대값 텍스트로 추가
        composed_img = cv2.putText(composed_img, str(np.max(score_map)), (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

        # 이미지 저장
        if self.isSave:
            from pathlib import Path
            name = Path(f_name).name
            rename = name.rsplit('.', 1)[0] + '_' + str(idx) + '.png'
            cv2.imwrite(os.path.join('./heatmap', rename), composed_img)

        fig.clear()
        plt.close(fig)

        return composed_img


