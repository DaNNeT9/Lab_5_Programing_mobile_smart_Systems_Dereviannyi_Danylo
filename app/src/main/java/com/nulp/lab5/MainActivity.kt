package com.nulp.lab5

import android.content.Context
import android.content.res.AssetFileDescriptor
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class MainActivity : AppCompatActivity(), SensorEventListener {

    private lateinit var sensorManager: SensorManager
    private var accelerometer: Sensor? = null
    private var gyroscope: Sensor? = null
    private lateinit var tvStatus: TextView

    // --- ML ЗМІННІ ---
    private var tflite: Interpreter? = null

    // Вхідний буфер: [1 пакет, 100 точок часу, 6 значень]
    private val inputBuffer = Array(1) { Array(100) { FloatArray(6) } }

    // Лічильник заповненості буфера
    private var dataIndex = 0

    // Поточні значення сенсорів
    private var ax = 0f; private var ay = 0f; private var az = 0f
    private var gx = 0f; private var gy = 0f; private var gz = 0f

    // Список класів (має збігатися з порядком у Colab)
    private val labels = listOf(
        "Bicycling",
        "Bus",
        "Running",
        "Still",
        "Walking"
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvStatus = findViewById(R.id.tvStatus)

        // 1. Завантаження моделі
        try {
            tflite = Interpreter(loadModelFile("activity_classifier.tflite"))
            tvStatus.text = "Модель завантажено!\nЗбираю дані..."
        } catch (e: Exception) {
            e.printStackTrace()
            tvStatus.text = "Помилка моделі: ${e.message}"
        }

        // 2. Ініціалізація сенсорів
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        gyroscope = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)

        // Кнопка STOP для очищення
        findViewById<Button>(R.id.btnStop).setOnClickListener {
            dataIndex = 0
            tvStatus.text = "Скинуто. Починаю спочатку..."
            tvStatus.setTextColor(resources.getColor(android.R.color.black, null))
        }

        // Заглушки для інших кнопок, щоб не видаляти їх з XML
        val dummyListener = { _: android.view.View -> }
        findViewById<Button>(R.id.btnWalk).setOnClickListener(dummyListener)
        findViewById<Button>(R.id.btnRun).setOnClickListener(dummyListener)
        findViewById<Button>(R.id.btnBike).setOnClickListener(dummyListener)
        findViewById<Button>(R.id.btnBus).setOnClickListener(dummyListener)
        findViewById<Button>(R.id.btnStill).setOnClickListener(dummyListener)
    }

    private fun loadModelFile(modelPath: String): MappedByteBuffer {
        val fileDescriptor: AssetFileDescriptor = assets.openFd(modelPath)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    override fun onResume() {
        super.onResume()
        accelerometer?.also { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
        gyroscope?.also { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
    }

    override fun onPause() {
        super.onPause()
        sensorManager.unregisterListener(this)
    }

    override fun onSensorChanged(event: SensorEvent?) {
        if (event == null) return
        if (tflite == null) return

        if (event.sensor.type == Sensor.TYPE_ACCELEROMETER) {
            ax = event.values[0]; ay = event.values[1]; az = event.values[2]
        } else if (event.sensor.type == Sensor.TYPE_GYROSCOPE) {
            gx = event.values[0]; gy = event.values[1]; gz = event.values[2]
        }

        // Додаємо дані в буфер при кожному оновленні акселерометра
        if (event.sensor.type == Sensor.TYPE_ACCELEROMETER) {
            addFrameToBuffer()
        }
    }

    private fun addFrameToBuffer() {
        if (dataIndex < 100) {
            inputBuffer[0][dataIndex][0] = ax
            inputBuffer[0][dataIndex][1] = ay
            inputBuffer[0][dataIndex][2] = az
            inputBuffer[0][dataIndex][3] = gx
            inputBuffer[0][dataIndex][4] = gy
            inputBuffer[0][dataIndex][5] = gz
            dataIndex++
        } else {
            performInference()
            dataIndex = 0
        }
    }

    private fun performInference() {
        val outputBuffer = Array(1) { FloatArray(labels.size) }
        tflite?.run(inputBuffer, outputBuffer)

        val probabilities = outputBuffer[0]
        var maxIndex = 0
        var maxProb = 0f

        for (i in probabilities.indices) {
            if (probabilities[i] > maxProb) {
                maxProb = probabilities[i]
                maxIndex = i
            }
        }

        val resultClass = labels[maxIndex]
        val confidence = maxProb * 100

        runOnUiThread {
            tvStatus.text = "Результат:\n$resultClass\n(${String.format("%.1f", confidence)}%)"

            if (maxProb > 0.7) {
                tvStatus.setTextColor(resources.getColor(android.R.color.holo_green_dark, null))
            } else {
                tvStatus.setTextColor(resources.getColor(android.R.color.holo_red_dark, null))
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
}