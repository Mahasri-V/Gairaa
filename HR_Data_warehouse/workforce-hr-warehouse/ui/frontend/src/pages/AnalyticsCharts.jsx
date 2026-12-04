import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const gridColor = "#edf0f5";
const tickStyle = { fontSize: 10 };

export default function AnalyticsCharts({ type, data }) {
  if (type === "workforce") {
    return (
      <ResponsiveContainer width="100%" height={230}>
        <AreaChart data={data}>
          <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
          <XAxis dataKey="date" tick={tickStyle} />
          <YAxis allowDecimals={false} tick={tickStyle} />
          <Tooltip />
          <Area type="monotone" dataKey="employees" stroke="#3972d7" fill="#dce8ff" />
        </AreaChart>
      </ResponsiveContainer>
    );
  }

  if (type === "departments") {
    return (
      <ResponsiveContainer width="100%" height={230}>
        <BarChart data={data} layout="vertical" margin={{ left: 12 }}>
          <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
          <XAxis type="number" allowDecimals={false} tick={tickStyle} />
          <YAxis type="category" dataKey="name" width={105} tick={{ fontSize: 9 }} />
          <Tooltip />
          <Bar dataKey="employees" fill="#6d8ed4" radius={[0, 4, 4, 0]} />
        </BarChart>
      </ResponsiveContainer>
    );
  }

  if (type === "salary") {
    return (
      <ResponsiveContainer width="100%" height={230}>
        <BarChart data={data}>
          <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
          <XAxis dataKey="band" tick={{ fontSize: 9 }} />
          <YAxis allowDecimals={false} tick={tickStyle} />
          <Tooltip />
          <Bar dataKey="employees" fill="#8760c8" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={230}>
      <BarChart data={data}>
        <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
        <XAxis dataKey="status" tick={tickStyle} />
        <YAxis allowDecimals={false} tick={tickStyle} />
        <Tooltip />
        <Bar dataKey="records" fill="#399878" radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}
