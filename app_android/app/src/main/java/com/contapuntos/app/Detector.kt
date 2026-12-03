package com.contapuntos.app

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.util.Half
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/** Una detección, en píxeles de la foto original. */
class Candidato(val x0: Float, val y0: Float, val x1: Float, val y1: Float, val conf: Float) {
    val cx get() = (x0 + x1) / 2
    val cy get() = (y0 + y1) / 2
    val area get() = (x1 - x0) * (y1 - y0)
}

/** Un punto a dibujar. indice >= 0: lo detectó el modelo; < 0: lo agregó la usuaria a mano. */
data class Punto(val x: Float, val y: Float, val indice: Int, val conf: Float = 1f)

/**
 * Lo mismo que detector.py en la PC: achica la foto a un cuadrado (rellenando con gris),
 * corre el modelo y después se descartan los duplicados con filtrar().
 * Reutiliza los buffers entre cuadros para evitar pausas de memoria en el modo en vivo,
 * y soporta automáticamente modelos ONNX tanto en FP32 como en FP16.
 */
class Detector(contexto: Context) : Closeable {
    private val env = OrtEnvironment.getEnvironment()
    private val sesion: OrtSession
    private val entrada: String
    private val esFp16: Boolean

    // tamaño con el que se exportó el modelo (960 hoy); se lee del modelo para no tener que tocar la app
    private val lado: Int

    // buffers reutilizables (ahorran ~22 MB de asignaciones por cuadro en cámara en vivo)
    private val lienzo: Bitmap
    private val canvas: Canvas
    private val pintura = Paint(Paint.FILTER_BITMAP_FLAG)
    private val rectDestino = Rect()
    private val area: Int
    private val pix: IntArray
    private val floats: FloatArray?
    private val bufFloat: FloatBuffer?
    private val shorts: ShortArray?
    private val bufShort: ShortBuffer?
    private val formaEntrada: LongArray

    init {
        val hilos = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
        val opciones = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(hilos)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            // intenta usar XNNPACK si está disponible en esta build de ONNX Runtime
            runCatching { addXnnpack(mapOf("intra_op_num_threads" to hilos.toString())) }
        }
        sesion = env.createSession(
            contexto.assets.open("detector_puntos.onnx").use { it.readBytes() },
            opciones,
        )
        entrada = sesion.inputNames.first()
        val infoEntrada = sesion.inputInfo[entrada]!!.info as TensorInfo
        lado = infoEntrada.shape[2].toInt()
        esFp16 = infoEntrada.type == OnnxJavaType.FLOAT16

        lienzo = Bitmap.createBitmap(lado, lado, Bitmap.Config.ARGB_8888)
        canvas = Canvas(lienzo)
        area = lado * lado
        pix = IntArray(area)
        formaEntrada = longArrayOf(1, 3, lado.toLong(), lado.toLong())

        if (esFp16) {
            floats = null
            bufFloat = null
            shorts = ShortArray(3 * area)
            bufShort = ByteBuffer.allocateDirect(3 * area * 2).order(ByteOrder.nativeOrder()).asShortBuffer()
        } else {
            floats = FloatArray(3 * area)
            bufFloat = ByteBuffer.allocateDirect(3 * area * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            shorts = null
            bufShort = null
        }
    }

    /** Corre el modelo una sola vez. Devuelve todo lo que supera CONF_MIN, de mayor a menor confianza;
     *  la barra de sensibilidad después filtra esta lista sin volver a correr el modelo. */
    @Synchronized
    fun candidatos(foto: Bitmap): List<Candidato> {
        val w = foto.width
        val h = foto.height
        val r = minOf(lado.toFloat() / w, lado.toFloat() / h)
        val nw = Math.round(w * r)
        val nh = Math.round(h * r)
        val px = (lado - nw) / 2
        val py = (lado - nh) / 2

        canvas.drawColor(android.graphics.Color.rgb(114, 114, 114))
        rectDestino.set(px, py, px + nw, py + nh)
        canvas.drawBitmap(foto, null, rectDestino, pintura)

        lienzo.getPixels(pix, 0, lado, 0, 0, lado, lado)
        val a2 = 2 * area
        val lista = ArrayList<Candidato>()

        if (esFp16) {
            val sh = shorts!!
            val bs = bufShort!!
            for (i in 0 until area) {
                val p = pix[i]
                sh[i] = TABLA_FP16[(p shr 16) and 255]
                sh[area + i] = TABLA_FP16[(p shr 8) and 255]
                sh[a2 + i] = TABLA_FP16[p and 255]
            }
            bs.clear()
            bs.put(sh)
            bs.flip()

            val salida = OnnxTensor.createTensor(env, bs, formaEntrada, OnnxJavaType.FLOAT16).use { t ->
                sesion.run(mapOf(entrada to t)).use { res ->
                    val sb = (res[0] as OnnxTensor).shortBuffer
                    ShortArray(sb.remaining()).also { sb.get(it) }
                }
            }
            // salida [1, 5, n] en FP16: solo convertimos las cajas que superan CONF_MIN
            val n = salida.size / 5
            for (i in 0 until n) {
                val s = Half.toFloat(salida[4 * n + i])
                if (s < CONF_MIN) continue
                val cx = (Half.toFloat(salida[i]) - px) / r
                val cy = (Half.toFloat(salida[n + i]) - py) / r
                val bw = Half.toFloat(salida[2 * n + i]) / r
                val bh = Half.toFloat(salida[3 * n + i]) / r
                lista += Candidato(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, s)
            }
        } else {
            val fl = floats!!
            val bf = bufFloat!!
            val inv255 = 1f / 255f
            for (i in 0 until area) {
                val p = pix[i]
                fl[i] = ((p shr 16) and 255) * inv255
                fl[area + i] = ((p shr 8) and 255) * inv255
                fl[a2 + i] = (p and 255) * inv255
            }
            bf.clear()
            bf.put(fl)
            bf.flip()

            val salida = OnnxTensor.createTensor(env, bf, formaEntrada).use { t ->
                sesion.run(mapOf(entrada to t)).use { res ->
                    val fb = (res[0] as OnnxTensor).floatBuffer
                    FloatArray(fb.remaining()).also { fb.get(it) }
                }
            }
            val n = salida.size / 5
            for (i in 0 until n) {
                val s = salida[4 * n + i]
                if (s < CONF_MIN) continue
                val cx = (salida[i] - px) / r
                val cy = (salida[n + i] - py) / r
                val bw = salida[2 * n + i] / r
                val bh = salida[3 * n + i] / r
                lista += Candidato(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, s)
            }
        }

        lista.sortByDescending { it.conf }
        return lista
    }

    override fun close() {
        runCatching { sesion.close() }
        if (!lienzo.isRecycled) lienzo.recycle()
    }

    companion object {
        const val CONF_MIN = 0.1f
        const val UMBRAL_DUDOSO = 0.5f

        // Tabla de conversión 0..255 -> FP16 (evita divisiones y conversiones por cada píxel)
        private val TABLA_FP16 = ShortArray(256) { Half.toHalf(it / 255f) }

        @Volatile
        private var instancia: Detector? = null

        /** Reutiliza la misma instancia entre rotaciones para no recargar el modelo. */
        fun obtener(contexto: Context): Detector =
            instancia ?: synchronized(this) {
                instancia ?: Detector(contexto.applicationContext).also { instancia = it }
            }
    }
}

/** Se queda con los candidatos que superan [conf] y descarta los que se pisan más que [iou] con uno mejor.
 *  Igual que SOLAPAMIENTO en config.py. [c] tiene que venir ordenada de mayor a menor confianza. */
fun filtrar(c: List<Candidato>, conf: Float, iou: Float = 0.4f, max: Int = 1000): List<Int> {
    val quedan = ArrayList<Int>()
    for (i in c.indices) {
        val a = c[i]
        if (a.conf < conf) break
        var ok = true
        for (j in quedan) {
            val b = c[j]
            val iw = minOf(a.x1, b.x1) - maxOf(a.x0, b.x0)
            if (iw <= 0) continue
            val ih = minOf(a.y1, b.y1) - maxOf(a.y0, b.y0)
            if (ih <= 0) continue
            val inter = iw * ih
            if (inter / (a.area + b.area - inter) > iou) {
                ok = false
                break
            }
        }
        if (ok) {
            quedan += i
            if (quedan.size >= max) break
        }
    }
    return quedan
}

/** Ángulo de la aguja (la recta que mejor pasa por los puntos), en radianes; 0 = horizontal. */
fun anguloAguja(p: List<Punto>): Float {
    val mx = p.map { it.x }.average().toFloat()
    val my = p.map { it.y }.average().toFloat()
    var sxx = 0f
    var syy = 0f
    var sxy = 0f
    for (q in p) {
        val dx = q.x - mx
        val dy = q.y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    }
    return 0.5f * atan2(2 * sxy, sxx - syy)
}

/** Ordena los puntos de una aguja (recta o curva/circular) de punta a punta:
 *  de izquierda a derecha, o de arriba a abajo si está parada. */
fun ordenarAguja(p: List<Punto>): List<Punto> {
    val n = p.size
    if (n < 2) return p
    if (n == 2) {
        val a = p[0]
        val b = p[1]
        val dx = b.x - a.x
        val dy = b.y - a.y
        return if (dx < -0.05f * hypot(dx, dy) || (abs(dx) <= 0.05f * hypot(dx, dy) && dy < 0)) listOf(b, a) else p
    }

    // Árbol de expansión mínima (Prim): une cada punto con su vecino inmediato sobre la aguja,
    // respetando tanto agujas rectas como curvas o circulares.
    val enArbol = BooleanArray(n)
    val distMin = FloatArray(n) { Float.MAX_VALUE }
    val padre = IntArray(n) { -1 }
    val adj = Array(n) { ArrayList<Int>() }
    distMin[0] = 0f

    for (paso in 0 until n) {
        var u = -1
        var mejor = Float.MAX_VALUE
        for (i in 0 until n) {
            if (!enArbol[i] && distMin[i] < mejor) {
                mejor = distMin[i]
                u = i
            }
        }
        if (u < 0) break
        enArbol[u] = true
        if (padre[u] >= 0) {
            adj[u].add(padre[u])
            adj[padre[u]].add(u)
        }
        val pu = p[u]
        for (v in 0 until n) {
            if (enArbol[v]) continue
            val d = hypot(pu.x - p[v].x, pu.y - p[v].y)
            if (d < distMin[v]) {
                distMin[v] = d
                padre[v] = u
            }
        }
    }

    // Dos pasadas para encontrar el camino más largo (el diámetro del árbol = punta a punta de la aguja)
    fun masLejano(inicio: Int): Pair<Int, IntArray> {
        val dist = FloatArray(n) { -1f }
        val prev = IntArray(n) { -1 }
        val cola = ArrayDeque<Int>()
        dist[inicio] = 0f
        cola.add(inicio)
        var lejano = inicio
        while (cola.isNotEmpty()) {
            val u = cola.removeFirst()
            if (dist[u] > dist[lejano]) lejano = u
            for (v in adj[u]) {
                if (dist[v] < 0f) {
                    dist[v] = dist[u] + hypot(p[u].x - p[v].x, p[u].y - p[v].y)
                    prev[v] = u
                    cola.add(v)
                }
            }
        }
        return lejano to prev
    }

    val (extremoA, _) = masLejano(0)
    val (extremoB, prevB) = masLejano(extremoA)

    // Reconstruye la columna vertebral (de extremoA a extremoB)
    val columna = ArrayList<Int>()
    var cur = extremoB
    while (cur >= 0) {
        columna.add(cur)
        cur = prevB[cur]
    }
    columna.reverse()

    // Orienta la aguja de izquierda a derecha (o de arriba a abajo si está parada)
    val primero = p[columna.first()]
    val ultimo = p[columna.last()]
    val dx = ultimo.x - primero.x
    val dy = ultimo.y - primero.y
    val largo = hypot(dx, dy)
    if (largo > 1e-3f) {
        val ux = dx / largo
        val uy = dy / largo
        if (ux < -0.05f || (abs(ux) <= 0.05f && uy < 0)) columna.reverse()
    } else {
        // Caso raro (lazo casi cerrado): orienta según eje principal
        val ang = anguloAguja(p)
        val cx = cos(ang)
        val cy = sin(ang)
        val dir = (p[columna[1]].x - primero.x) * cx + (p[columna[1]].y - primero.y) * cy
        if (dir < 0) columna.reverse()
    }

    // Recorre la columna vertebral insertando cualquier rama corta (ej. dos puntos muy juntos) en su lugar
    val enColumna = BooleanArray(n)
    for (idx in columna) enColumna[idx] = true
    val visitado = BooleanArray(n)
    val resultado = ArrayList<Punto>(n)

    fun agregarRama(u: Int) {
        visitado[u] = true
        resultado.add(p[u])
        val vecinos = adj[u].filter { !visitado[it] && !enColumna[it] }
            .sortedBy { hypot(p[it].x - p[u].x, p[it].y - p[u].y) }
        for (v in vecinos) agregarRama(v)
    }

    for (u in columna) {
        if (!visitado[u]) {
            visitado[u] = true
            resultado.add(p[u])
            val ramas = adj[u].filter { !visitado[it] && !enColumna[it] }
                .sortedBy { hypot(p[it].x - p[u].x, p[it].y - p[u].y) }
            for (v in ramas) agregarRama(v)
        }
    }
    return resultado
}

/** Separa los puntos por aguja (puntos cerca unos de otros) para numerar una aguja entera antes de pasar
 *  a la siguiente. Las agujas van de izquierda a derecha según dónde empiezan. */
fun agujas(p: List<Punto>): List<List<Punto>> {
    if (p.size < 3) return if (p.isEmpty()) emptyList() else listOf(ordenarAguja(p))
    fun d(a: Punto, b: Punto) = hypot(a.x - b.x, a.y - b.y)
    // separación típica: la mediana de la distancia de cada punto a su vecino más cercano
    val vecino = p.indices.map { i -> p.indices.minOf { j -> if (i == j) Float.MAX_VALUE else d(p[i], p[j]) } }.sorted()
    val mediana = vecino[vecino.size / 2]
    val umbral = maxOf(mediana * 6f, 1f) // aguanta algunos puntos sin detectar en el medio de una aguja
    val grupo = IntArray(p.size) { -1 }
    var g = 0
    for (i in p.indices) {
        if (grupo[i] >= 0) continue
        grupo[i] = g
        val pendientes = ArrayDeque(listOf(i))
        while (pendientes.isNotEmpty()) {
            val a = pendientes.removeLast()
            for (j in p.indices) {
                if (grupo[j] < 0 && d(p[a], p[j]) <= umbral) {
                    grupo[j] = g
                    pendientes.add(j)
                }
            }
        }
        g++
    }
    return (0 until g)
        .map { k -> ordenarAguja(p.filterIndexed { i, _ -> grupo[i] == k }) }
        .sortedWith(compareBy({ it.first().x }, { it.first().y }))
}
