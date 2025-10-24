import sys
from PySide6.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox
from PySide6.QtGui import QPixmap
from PIL.ImageQt import ImageQt
from PySide6.QtCore import QObject, Signal, QRunnable, QThreadPool
from mainwindow_v1 import Ui_MainWindow
from stable_diffusion_engine3 import StableDiffusionEngine
import random

class WorkerSignals(QObject):
    finished = Signal(object, dict)
    error = Signal(str)

class Worker(QRunnable):
    def __init__(self, engine, prompt, num_inference_steps, guidance_scale, seed):
        super().__init__()
        self.engine = engine
        self.prompt = prompt
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.seed = seed
        self.signals = WorkerSignals()
        self._running = True

    def run(self):
        try:
            if not self._running:
                print("Worker stopped before starting")
                return

            generated_image, meta_data = self.engine.generate_image(
                prompt=self.prompt,
                num_inference_steps=self.num_inference_steps,
                guidance_scale=self.guidance_scale,
                seed=self.seed,
                stop_flag=lambda: not self._running
            )
            if self._running:
                self.signals.finished.emit(generated_image, meta_data)
            else:
                print("Worker stopped during generation.")
        except Exception as e:
            import traceback
            print(traceback.format_exc())
            self.signals.error.emit(str(e))

    def stop(self):
        self._running = False

class ConceptArtGenerator(QMainWindow):
    def __init__(self):
        super().__init__()
        self.worker = None
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        self.engine = StableDiffusionEngine()

        self.threadpool = QThreadPool()
        print(f'Multithreading with maximum {self.threadpool.maxThreadCount()} threads')
        self.ui.pushButton_4.setCheckable(True)
        self.ui.pushButton_4.clicked.connect(self.on_generate_clicked)

        self.ui.horizontalSlider.valueChanged.connect(self.update_value_loraA)
        self.ui.horizontalSlider_2.valueChanged.connect(self.update_value_steps)
        self.ui.horizontalSlider_3.valueChanged.connect(self.update_value_guidance)

        self.ui.pushButton_3.clicked.connect(self.generate_seed)

        self.ui.pushButton.clicked.connect(self.open_lora_file_browser)
        self.ui.pushButton_2.clicked.connect(self.open_ti_file_browser)

        self.ui.pushButton_5.clicked.connect(self.save_image)
        self.ui.pushButton_6.clicked.connect(self.clear_image)

        self.ui.pushButton_7.clicked.connect(self.clear_TI)
        self.ui.pushButton_8.clicked.connect(self.clear_LoRA)

    def stop_generation(self):
        if hasattr(self, "worker") and self.worker is not None:
            print("Stopping generation...")
            self.worker.stop()
        self.ui.label_7.setText("Generation stopped.")

    def clear_LoRA(self):
        self.ui.lineEdit_2.clear()

    def clear_TI(self):
        self.ui.lineEdit_3.clear()

    def clear_image(self):
        if self.ui.label_8.text() != "IMAGE":
            self.ui.label_8.clear()
            self.ui.label_8.setText("IMAGE")

    def save_image(self):
        pixmap = self.ui.label_8.pixmap()
        if pixmap.isNull():
            QMessageBox.warning(self, "Warning", "No image to save!")
            return

        prompt = self.ui.lineEdit.text()
        file_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            "image.png",
            "PNG Files (*.png);;JPEG Files (*.jpg *.jpeg)"
        )

        if not file_path:
            return

        if file_path.lower().endswith((".jpg", ".jpeg")):
            fmt = "JPEG"
        else:
            fmt = "PNG"

        if pixmap.save(file_path, fmt):
            QMessageBox.information(self, "Success", "Image saved successfully.")
        else:
            QMessageBox.critical(self, "Error", "Failed to save image.")

    def open_lora_file_browser(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select LoRA file",
            "",
            "All Files (*);;Text Files (*.txt)"
        )
        if file_path:
            self.ui.lineEdit_2.setText(file_path)
            print("Selected file:", file_path)

    def open_ti_file_browser(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Textual Inversion file",
            "",
            "All Files (*);;Text Files (*.txt)"
        )
        if file_path:
            self.ui.lineEdit_3.setText(file_path)
            print("Selected file:", file_path)

    def update_value_loraA(self, value):
        self.ui.label_9.setText(str(value/100.0))

    def update_value_steps(self, value):
        self.ui.label_10.setText(str(value))

    def update_value_guidance(self, value):
        new_value = 7.0 + value * 0.1
        self.ui.label_11.setText(str(f'{new_value:.1f}'))

    def generate_seed(self):
        seed = random.randint(1, 99999)
        self.ui.label_12.setText(str(seed))

    def on_generate_clicked(self):
        print('Generate button clicked')

        # self.ui.pushButton_4.setEnabled(False)

        prompt = self.ui.lineEdit.text()
        lora_path = self.ui.lineEdit_2.text()
        ti_path = self.ui.lineEdit_3.text()
        lora_alpha = float(self.ui.label_9.text())
        num_inference_steps = self.ui.horizontalSlider_2.value()
        guidance_scale = float(self.ui.label_11.text())
        seed = int(self.ui.label_12.text())
        trigger_word = self.ui.trigger_word.text()

        if prompt.strip() == "":
            # self.ui.label_7.setText('Prompt not given!')
            QMessageBox.warning(self, "Warning", "No prompt given!")
            self.ui.pushButton_4.setChecked(False)
            self.ui.pushButton_4.setText("GENERATE IMAGE")
            return

        if self.ui.pushButton_4.isChecked():
            self.ui.pushButton_4.setText("STOP GENERATING")
            self.ui.label_7.setText('Generating, please wait...')
            self.ui.pushButton_4.setEnabled(True)

            # Set LoRA if specified
            if lora_path:
                self.engine.set_lora(lora_path, lora_alpha)

            # Set Textual Inversion if specified
            if ti_path:
                self.engine.set_textual_inversion(ti_path, trigger_word)

            self.worker = Worker(
                engine=self.engine,
                prompt=prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed
            )

            self.worker.signals.finished.connect(self.on_generation_finished)
            self.worker.signals.error.connect(self.on_generation_error)

            self.threadpool.start(self.worker)
        else:
            self.ui.pushButton_4.setText("GENERATE IMAGE")
            self.ui.label_7.setText("")
            self.stop_generation()

    def on_generation_finished(self, generated_image, meta_data):
        if generated_image:
            q_image = ImageQt(generated_image)
            pixmap = QPixmap.fromImage(q_image)
            self.ui.label_8.setPixmap(pixmap.scaled(512, 512))
            self.ui.label_7.setText(f"Done! Took {meta_data['inference_time']:.2f}s.\nPeak VRAM Usage: {meta_data['peak_vram_mb']:.2f} MB")
        else:
            self.ui.label_7.setText(f"Error in generating image")

        # Reset button state
        self.ui.pushButton_4.setText("GENERATE IMAGE")
        self.ui.pushButton_4.setChecked(False)
        self.worker = None

    def on_generation_error(self, error_message):
        self.ui.label_7.setText(f"Error: {error_message}")
        self.ui.pushButton_4.setText("GENERATE IMAGE")
        self.ui.pushButton_4.setChecked(False)
        self.worker = None

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ConceptArtGenerator()
    window.show()
    sys.exit(app.exec())

'''
from PySide6.QtCore import QFile
from PySide6.QtUiTools import QUiLoader

app = QApplication()

loader = QUiLoader()

file = QFile('ui/v1.ui')

window = loader.load(file)
file.close()

window.show()
app.exec()
'''

